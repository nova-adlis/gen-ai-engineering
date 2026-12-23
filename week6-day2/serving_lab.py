#!/usr/bin/env python3
"""
Lab W6-D2: Model serving, versioning and rollbacks — memory, batching, capacity, quantisation, registry, canary, rollback
========================================================================================================================

OBJECTIVE
---------
Your fine-tuned model passed the Lesson 26 gate. Now it must serve real traffic, be identifiable, be released safely, and be
undoable. This lab measures the mechanisms behind each of those, with code you can read in one sitting.

  Part 1  Memory budget           weights + KV cache -> how many concurrent requests fit (real arithmetic, architecture numbers from memory)
  Part 2  Batching                static vs. continuous batching, latency/throughput knee, KV-slot cap (simulation of a serving loop)
  Part 3  Capacity + autoscaling  requests/s per replica at an SLO; spike + cold start vs. warm pool (uses Part 2; assumed traffic)
  Part 4  Quantised serving       int8/int4, per-tensor vs. group-wise, outliers (real code on SYNTHETIC weights)
  Part 5  Registry + versions     content-hashed release bundles, promotion rules, aliases, rollback by alias (real code, toy artifacts)
  Part 6  Canary release          shadow/canary sizes, detection time, harm, peeking and false rollbacks (simulation)
  Part 7  Rollback readiness      dependency check (index, embedder, state) and time-to-recover (real code, assumed numbers)
  Part 8  (Ollama, optional)      your machine: cold vs. warm start, decode/prefill speed, concurrency scaling, model digests

WHAT YOU SHOULD LEARN
---------------------
* Serving capacity is a MEMORY problem first (weights + KV cache), then a scheduling problem (batching), then a cost problem.
* Continuous batching raises throughput without wrecking time-to-first-token; the max batch size has a knee.
* "A model version" is a BUNDLE (weights, adapter, tokenizer, template, prompt, decoding, quantisation, engine, eval report), not a name.
* Promotion should be refused unless the evidence matches the exact bundle being promoted.
* A small canary detects only large problems quickly; checking every minute with a loose threshold causes false rollbacks.
* A rollback is only possible if the old version, its data (index, memory schema) and a warm path still exist.

HONESTY NOTE
------------
Architecture numbers (layers, KV heads, parameter counts) are from memory of public model cards; check them before relying on them.
Parts 1, 4, 5 and the dependency check in Part 7 are REAL computations/code (Part 4 on synthetic weights). Parts 2, 3, 6 and the
time model in Part 7 are SIMULATIONS or arithmetic with step times, traffic, failure rates, bandwidths and costs that I ASSUMED; they
show mechanisms and orders of magnitude, not the speed of any particular engine or GPU. Part 8 measures your machine; I could only test
its plumbing against an in-process stand-in, so your run is the first real measurement.

USAGE
-----
    python3 serving_lab.py --no-llm
    python3 serving_lab.py                              # + Part 8 (the two smallest installed chat models)
    python3 serving_lab.py --models qwen2.5:7b,llama3.2:3b
"""

import argparse
import hashlib
import json
import math
import os
import random
import threading
import time
import urllib.error
import urllib.request
from collections import deque
from statistics import NormalDist

OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://localhost:11434")
EMBED_HINTS = ("embed", "bge", "minilm", "mxbai", "arctic", "nomic", "e5", "gte", "rerank")


def banner(t):
    print("\n" + "=" * 100 + f"\n{t}\n" + "=" * 100)


def mean(xs):
    xs = list(xs)
    return sum(xs) / len(xs) if xs else float("nan")


def pct(xs, q):
    xs = sorted(xs)
    if not xs:
        return float("nan")
    k = (len(xs) - 1) * q
    lo, hi = int(math.floor(k)), int(math.ceil(k))
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)


# ======================================================================================================================
# PART 1 — Memory budget: weights + KV cache
# ======================================================================================================================
# (name, parameters, layers, kv_heads, head_dim) — from memory of public model cards; verify before use.
ARCHS = {
    "7B  MHA (Llama-2-7B-like)": (6.74e9, 32, 32, 128),
    "8B  GQA (Llama-3-8B-like)": (8.03e9, 32, 8, 128),
    "70B GQA (Llama-3-70B-like)": (70.6e9, 80, 8, 128),
}
# effective bits per weight. 4-bit group-32 with an fp16 scale per group: (32*4 + 16)/32 = 4.5 bits (same layout as GGML Q4_0, from memory).
BITS = {"fp16": 16.0, "int8": 8.0, "4-bit": 4.5}
RUNTIME_OVERHEAD_GB = 1.5   # ASSUMED: CUDA/Metal context, activations, fragmentation


def kv_bytes_per_token(layers, kv_heads, head_dim, kv_bytes=2):
    # 2 = one K and one V tensor, per layer, per KV head, per head dimension
    return 2 * layers * kv_heads * head_dim * kv_bytes


def part1():
    banner("PART 1 — Memory budget: weights + KV cache decide how many requests fit")
    print("KV cache per token = 2 (K and V) x layers x KV heads x head dim x bytes per value. It grows with every token of every concurrent request.\n")
    print(f"{'architecture':<28}{'params':>8}{'weights fp16':>14}{'int8':>8}{'4-bit':>8}{'KV KiB/token (fp16)':>22}{'KV MiB @ 4096 tokens':>23}")
    for name, (p, L, kvh, hd) in ARCHS.items():
        kv = kv_bytes_per_token(L, kvh, hd)
        print(f"{name:<28}{p / 1e9:>7.1f}B{p * BITS['fp16'] / 8 / 1e9:>12.1f}GB{p * BITS['int8'] / 8 / 1e9:>6.1f}GB{p * BITS['4-bit'] / 8 / 1e9:>6.1f}GB"
              f"{kv / 1024:>22.0f}{kv * 4096 / 2**20:>23.0f}")
    print("\nGrouped-query attention (GQA: fewer KV heads than query heads) cuts the KV cache 4x here (7B MHA 512 KiB/token vs. 8B GQA 128 KiB/token).\n")

    budgets = {"24 GB GPU": 24.0, "80 GB GPU": 80.0, "32 GB Apple M1 Pro (ASSUMED 70% usable)": 32.0 * 0.70}
    rows = [
        ("7B  MHA (Llama-2-7B-like)", "fp16", "24 GB GPU", 2),
        ("8B  GQA (Llama-3-8B-like)", "fp16", "24 GB GPU", 2),
        ("8B  GQA (Llama-3-8B-like)", "4-bit", "24 GB GPU", 2),
        ("8B  GQA (Llama-3-8B-like)", "4-bit", "24 GB GPU", 1),
        ("8B  GQA (Llama-3-8B-like)", "fp16", "32 GB Apple M1 Pro (ASSUMED 70% usable)", 2),
        ("8B  GQA (Llama-3-8B-like)", "4-bit", "32 GB Apple M1 Pro (ASSUMED 70% usable)", 2),
        ("70B GQA (Llama-3-70B-like)", "fp16", "80 GB GPU", 2),
        ("70B GQA (Llama-3-70B-like)", "int8", "80 GB GPU", 2),
        ("70B GQA (Llama-3-70B-like)", "4-bit", "80 GB GPU", 2),
        ("70B GQA (Llama-3-70B-like)", "4-bit", "32 GB Apple M1 Pro (ASSUMED 70% usable)", 2),
    ]
    print(f"Runtime overhead ASSUMED {RUNTIME_OVERHEAD_GB} GB. Context per request: 4096 tokens.\n")
    print(f"{'model':<28}{'weights':>8}{'KV':>5}{'memory budget':<42}{'weights GB':>11}{'free for KV':>12}{'KV tokens':>11}{'seqs @4k':>10}")
    out = {}
    for arch, prec, bname, kvb in rows:
        p, L, kvh, hd = ARCHS[arch]
        w = p * BITS[prec] / 8 / 1e9
        free = budgets[bname] - w - RUNTIME_OVERHEAD_GB
        per_tok = kv_bytes_per_token(L, kvh, hd, kvb)
        if free <= 0:
            res = "does not fit"
            tokens, seqs = 0, 0
        else:
            tokens = int(free * 1e9 / per_tok)
            seqs = tokens // 4096
            res = f"{free:>9.1f} GB{tokens:>11,}{seqs:>10}"
        out[(arch, prec, bname, kvb)] = seqs
        label = "fp16" if kvb == 2 else "fp8"
        if free <= 0:
            print(f"{arch:<28}{prec:>8}{label:>5} {bname:<41}{w:>9.1f}   {res}")
        else:
            print(f"{arch:<28}{prec:>8}{label:>5} {bname:<41}{w:>9.1f}   {res}")
    print("\nReading: quantising weights frees memory for KV cache, which means more concurrent requests, not just 'a smaller file'. "
          "Quantising the KV cache itself (fp8) doubles the sequences again. Long contexts eat the budget: at 32k tokens each request needs 8x the KV of 4k.")
    return out


# ======================================================================================================================
# PART 2 — Batching: static vs. continuous
# ======================================================================================================================
T0, T1, PF = 0.025, 0.0006, 0.00015   # ASSUMED: decode step fixed cost (reading weights), per-sequence cost, per prompt-token prefill cost (seconds)
SLO_TTFT, SLO_ITL = 2.0, 0.100        # ASSUMED SLO: first token within 2 s, mean inter-token latency <= 100 ms


def gen_requests(lam, horizon, seed):
    rng = random.Random(seed)
    t, reqs = 0.0, []
    while True:
        t += rng.expovariate(lam)
        if t > horizon:
            return reqs
        prompt = int(min(2000, max(20, rng.lognormvariate(5.3, 0.6))))   # median ~200 tokens, mean ~240
        out = int(min(800, max(8, rng.lognormvariate(4.6, 0.8))))        # median ~100 tokens, mean ~137, long tail
        reqs.append((t, prompt, out))


def simulate(reqs, mode, max_batch):
    """One decode iteration = T0 + T1 x slots + PF x (prompt tokens admitted in this iteration).
       continuous: finished sequences leave and waiting ones join at EVERY iteration.
       static: a batch is formed only when the server is idle and runs until its longest sequence ends (finished slots sit idle)."""
    n = len(reqs)
    ai, now = 0, 0.0
    waiting, running = deque(), []
    first, done = [None] * n, [None] * n
    static_slots = 0
    iterations = 0
    while ai < n or waiting or running:
        if not running and not waiting:
            now = max(now, reqs[ai][0])
        while ai < n and reqs[ai][0] <= now:
            waiting.append(ai)
            ai += 1
        newp = 0
        if mode == "continuous" or not running:
            while waiting and len(running) < max_batch:
                i = waiting.popleft()
                running.append([i, reqs[i][2]])
                newp += reqs[i][1]
            if mode == "static":
                static_slots = len(running)
        slots = len(running) if mode == "continuous" else static_slots
        now += T0 + T1 * slots + PF * newp
        iterations += 1
        for r in running:
            if r[1] > 0:
                if first[r[0]] is None:
                    first[r[0]] = now
                r[1] -= 1
                if r[1] == 0:
                    done[r[0]] = now
        if mode == "continuous":
            running = [r for r in running if r[1] > 0]
        elif all(r[1] == 0 for r in running):
            running = []
    ttft = [first[i] - reqs[i][0] for i in range(n)]
    itl = [(done[i] - first[i]) / max(1, reqs[i][2] - 1) for i in range(n)]
    e2e = [done[i] - reqs[i][0] for i in range(n)]
    good = sum(1 for i in range(n) if ttft[i] <= SLO_TTFT and itl[i] <= SLO_ITL) / n
    tokens = sum(r[2] for r in reqs)
    return {"n": n, "ttft50": pct(ttft, .5), "ttft95": pct(ttft, .95), "itl95": pct(itl, .95), "e2e95": pct(e2e, .95),
            "tok_s": tokens / (max(done) - reqs[0][0]), "good": good, "e2e_mean": mean(e2e), "end": max(done), "iters": iterations}


def part2():
    banner("PART 2 — Batching: static vs. continuous (simulated serving loop, ASSUMED step times)")
    print(f"Decode step = {T0 * 1000:.0f} ms + {T1 * 1000:.1f} ms per sequence in the batch; prefill {PF * 1000:.2f} ms per prompt token. "
          f"Requests: Poisson arrivals, prompt median ~200 tokens, output median ~100 tokens with a long tail (max 800).")
    print(f"SLO (ASSUMED): time to first token <= {SLO_TTFT:.0f} s and mean inter-token latency <= {SLO_ITL * 1000:.0f} ms. 400 s of traffic per row.\n")
    print("2a. Same hardware, same max batch (32), different scheduler")
    print(f"{'req/s':>6}{'scheduler':>12}{'tokens/s':>10}{'TTFT p50':>10}{'TTFT p95':>10}{'ITL p95 ms':>11}{'E2E p95 s':>10}{'within SLO':>11}")
    for lam in (1.0, 2.0, 3.0, 4.0):
        reqs = gen_requests(lam, 400, seed=int(lam * 10))
        for mode in ("static", "continuous"):
            r = simulate(reqs, mode, 32)
            print(f"{lam:>6.1f}{mode:>12}{r['tok_s']:>10.0f}{r['ttft50']:>9.2f}s{r['ttft95']:>9.2f}s{r['itl95'] * 1000:>11.0f}{r['e2e95']:>10.1f}{r['good']:>10.0%}")
    print("(Static here takes whatever is waiting when the server goes idle. A batching window forms bigger batches but adds waiting time; neither fixes waiting for the longest sequence.)")
    print("\n2b. Continuous batching at 3.5 requests/s: where is the knee in max batch size?")
    print(f"{'max batch':>10}{'tokens/s':>10}{'TTFT p50':>10}{'TTFT p95':>10}{'ITL p95 ms':>11}{'within SLO':>11}")
    reqs = gen_requests(3.5, 400, seed=35)
    for b in (1, 2, 4, 8, 16, 32, 64):
        r = simulate(reqs, "continuous", b)
        print(f"{b:>10}{r['tok_s']:>10.0f}{r['ttft50']:>9.2f}s{r['ttft95']:>9.2f}s{r['itl95'] * 1000:>11.0f}{r['good']:>10.0%}")
    print("\n2c. The KV-cache cap from Part 1 limits the batch (3.5 requests/s, continuous)")
    print(f"{'concurrent sequences the memory allows':<42}{'tokens/s':>10}{'TTFT p95':>10}{'within SLO':>11}")
    for label, b in (("8B fp16 on a 24 GB GPU", 11), ("8B 4-bit on a 24 GB GPU", 33), ("8B 4-bit + fp8 KV on a 24 GB GPU", 66)):
        r = simulate(reqs, "continuous", b)
        print(f"{label + f' (cap {b})':<42}{r['tok_s']:>10.0f}{r['ttft95']:>9.2f}s{r['good']:>10.0%}")
    print("(Held-constant assumption: the same step times for every cap. In practice a 4-bit model also reads fewer bytes per step, so it is usually faster too.)")


# ======================================================================================================================
# PART 3 — Capacity planning and autoscaling
# ======================================================================================================================
def capacity_rps():
    best, best_r = 0.0, None
    for lam in [x / 2 for x in range(2, 14)]:
        r = simulate(gen_requests(lam, 300, seed=int(lam * 100)), "continuous", 32)
        if r["good"] >= 0.95:
            best, best_r = lam, r
        else:
            break
    return best, best_r


def autoscale(traffic, cap, delay, min_rep, target_util=0.7, cooldown=5):
    ready, pending, last_up = min_rep, [], -999
    overload_min, shed, rep_min = 0, 0.0, 0.0
    total = 0.0
    for t, rps in enumerate(traffic):
        ready += sum(c for rt, c in pending if rt <= t)
        pending = [(rt, c) for rt, c in pending if rt > t]
        observed = traffic[t - 1] if t > 0 else rps
        desired = max(min_rep, math.ceil(observed / (cap * target_util)))
        inflight = sum(c for _, c in pending)
        if desired > ready + inflight:
            pending.append((t + delay, desired - ready - inflight))
            last_up = t
        elif desired < ready and t - last_up >= cooldown:
            ready = max(desired, min_rep)
        capacity = ready * cap
        if rps > capacity:
            overload_min += 1
            shed += (rps - capacity) * 60
        total += rps * 60
        rep_min += ready + sum(c for _, c in pending)
    return overload_min, shed / total, rep_min


def part3():
    banner("PART 3 — Capacity planning and autoscaling (uses the Part 2 simulator; traffic is ASSUMED)")
    cap, cr = capacity_rps()
    print(f"3a. One replica (continuous batching, max batch 32) meets the SLO for >= 95% of requests up to about {cap:.1f} requests/s (Part 2 model).")
    print(f"    Little's law: requests in flight = arrival rate x time in system = {cap:.1f} x {cr['e2e_mean']:.1f} s = about {cap * cr['e2e_mean']:.0f} requests at once. "
          "That number must fit under both the batch limit and the KV-cache budget from Part 1 (Part 2c showed what happens when the cap is below it).\n")
    base, peak = 6.0, 22.0
    traffic = []
    for m in range(120):
        r = base + 1.0 * math.sin(m / 9.0)
        if 40 <= m < 43:
            r = base + (peak - base) * (m - 39) / 3
        elif 43 <= m < 55:
            r = peak
        elif 55 <= m < 58:
            r = peak - (peak - base) * (m - 54) / 3
        traffic.append(r)
    need_peak = math.ceil(peak / cap)
    print(f"3b. Traffic (ASSUMED): about {base:.0f} requests/s, a 15-minute spike to {peak:.0f} requests/s at minute 40. Peak needs {need_peak} replicas at 100% utilisation.")
    print("    Reactive autoscaler: target 70% utilisation, looks at the previous minute, scales down after a 5-minute cooldown. New replicas are billed while starting.\n")
    print(f"{'policy':<44}{'minutes over capacity':>22}{'requests turned away/slowed':>29}{'replica-minutes':>17}")
    for label, delay, minrep in (("cold start 1 min (small model, image cached)", 1, 1), ("cold start 5 min (16 GB weights to pull)", 5, 1),
                                 ("cold start 10 min (140 GB weights to pull)", 10, 1), (f"10 min cold start + warm pool of {need_peak}", 10, need_peak)):
        o, s, rm = autoscale(traffic, cap, delay, minrep)
        print(f"{label:<44}{o:>22}{s:>29.1%}{rm:>17.0f}")
    print("\nReading: autoscaling reacts, but weights take minutes to load. For a spike you can predict, schedule capacity ahead; for one you cannot, "
          "pay for a warm pool or accept degradation (queue limits, shorter max output, a smaller fallback model).")
    return cap


# ======================================================================================================================
# PART 4 — Quantised serving (real code, synthetic weights)
# ======================================================================================================================
def quantize(W, bits, mode):
    """Symmetric round-to-nearest. mode: 'tensor', 'row', or an int group size (groups run along each row)."""
    qmax = 2 ** (bits - 1) - 1
    flat_scale = None
    if mode == "tensor":
        flat_scale = max(abs(v) for row in W for v in row) / qmax
    out = []
    for row in W:
        g = len(row) if mode in ("row", "tensor") else mode
        qrow = []
        for s in range(0, len(row), g):
            chunk = row[s:s + g]
            scale = flat_scale if flat_scale is not None else (max(abs(v) for v in chunk) / qmax or 1.0)
            qrow.extend(max(-qmax, min(qmax, round(v / scale))) * scale for v in chunk)
        out.append(qrow)
    return out


def matvec(W, x):
    return [sum(map(float.__mul__, row, x)) for row in W]


def rel_err(Wq, W, xs):
    num = den = 0.0
    for x in xs:
        y, yq = matvec(W, x), matvec(Wq, x)
        num += sum((a - b) ** 2 for a, b in zip(y, yq))
        den += sum(a * a for a in y)
    return math.sqrt(num / den)


def part4():
    banner("PART 4 — Quantised serving: how much error, and why group-wise scales matter (real code, SYNTHETIC weights)")
    rng = random.Random(4)
    rows, cols = 64, 512
    base = [[rng.gauss(0, 0.02) for _ in range(cols)] for _ in range(rows)]
    outl = [r[:] for r in base]
    n_out = 0
    for r in outl:                       # ASSUMED structure: ~0.3% of weights are 15x larger (real LLM weights/activations have outlier channels)
        for j in range(cols):
            if rng.random() < 0.003:
                r[j] *= 15
                n_out += 1
    xs = [[rng.gauss(0, 1) for _ in range(cols)] for _ in range(16)]
    print(f"A {rows}x{cols} weight matrix ({rows * cols:,} values), Gaussian; variant 2 adds {n_out} outliers (15x larger). Output error = ||Wx - Wq x|| / ||Wx|| over 16 random inputs.\n")
    print(f"{'scheme':<26}{'bits/weight':>12}{'8B model size':>15}{'error, no outliers':>20}{'error, with outliers':>22}")
    schemes = [("fp16 (reference)", None, None), ("int8 per-tensor", 8, "tensor"), ("int8 per-row", 8, "row"), ("int8 group 32", 8, 32),
               ("int4 per-tensor", 4, "tensor"), ("int4 per-row", 4, "row"), ("int4 group 128", 4, 128), ("int4 group 32", 4, 32), ("int4 group 16", 4, 16)]
    res = {}
    for name, bits, mode in schemes:
        if bits is None:
            print(f"{name:<26}{16.0:>12.2f}{8.03e9 * 16 / 8 / 1e9:>13.1f}GB{'0.0000':>20}{'0.0000':>22}")
            continue
        g = cols if mode in ("tensor", "row") else mode
        bpw = bits + 16 / g if isinstance(mode, int) else bits
        e1, e2 = rel_err(quantize(base, bits, mode), base, xs), rel_err(quantize(outl, bits, mode), outl, xs)
        res[name] = (e1, e2)
        print(f"{name:<26}{bpw:>12.2f}{8.03e9 * bpw / 8 / 1e9:>13.1f}GB{e1:>20.4f}{e2:>22.4f}")
    print("\nReading: int8 is nearly lossless on this matrix; at 4 bits the choice of scale granularity matters, and outliers hurt per-tensor/per-row scales most, "
          "because one large value forces a coarse step on all its neighbours. Smaller groups cost extra bits for scales (group 32 = 4.5 bits per weight).")
    print("This is WEIGHT error on synthetic data. It does not tell you task quality: re-run your Lesson 26 evaluation and gate on the quantised build.")
    return res


# ======================================================================================================================
# PART 5 — Registry, release bundles, promotion, rollback
# ======================================================================================================================
def sha(b):
    if isinstance(b, str):
        b = b.encode()
    return hashlib.sha256(b).hexdigest()


class Registry:
    def __init__(self, required_evalset):
        self.artifacts = {}     # digest -> {"kind", "name", "meta"}
        self.bundles = {}       # bundle id -> manifest
        self.evals = {}         # bundle id -> {"verdict", "evalset", "note"}
        self.alias = {}         # alias -> bundle id
        self.log = []           # audit trail
        self.required_evalset = required_evalset
        self.clock = 0

    def add_artifact(self, kind, name, content, **meta):
        d = sha(content)[:12]
        self.artifacts[d] = {"kind": kind, "name": name, "meta": meta}
        return d

    def add_bundle(self, **fields):
        manifest = json.dumps(fields, sort_keys=True)
        bid = "b-" + sha(manifest)[:10]
        self.bundles[bid] = fields
        return bid

    def add_eval(self, bid, verdict, evalset, note=""):
        self.evals[bid] = {"verdict": verdict, "evalset": evalset, "note": note}

    def _log(self, what, why):
        self.clock += 1
        self.log.append((self.clock, what, why))

    def check_promotable(self, bid):
        b = self.bundles.get(bid)
        if b is None:
            return False, "unknown bundle"
        ad = self.artifacts.get(b["adapter"])
        if ad and ad["meta"].get("base") != b["base"]:
            return False, f"adapter was trained on base {ad['meta'].get('base')}, bundle uses base {b['base']}"
        ev = self.evals.get(bid)
        if ev is None:
            return False, "no evaluation report for exactly this bundle"
        if ev["evalset"] != self.required_evalset:
            return False, f"evaluated on {ev['evalset']}, policy requires {self.required_evalset}"
        if ev["verdict"] != "PASS":
            return False, f"gate verdict {ev['verdict']} ({ev['note']})"
        return True, "ok"

    def promote(self, alias, bid):
        ok, why = self.check_promotable(bid)
        if not ok:
            self._log(f"REFUSED  {alias} -> {bid}", why)
            return False, why
        prev = self.alias.get(alias)
        self.alias[alias] = bid
        if prev:
            self.alias["previous"] = prev
        self._log(f"PROMOTED {alias} -> {bid}", f"previous kept as 'previous' = {prev}")
        return True, "ok"

    def rollback(self, alias, why):
        prev = self.alias.get("previous")
        if prev is None:
            return False
        cur = self.alias[alias]
        self.alias[alias], self.alias["previous"] = prev, cur
        self._log(f"ROLLBACK {alias} {cur} -> {prev}", why)
        return True


def part5():
    banner("PART 5 — Registry and release bundles: what 'a model version' really is (real code, toy artifacts)")
    reg = Registry(required_evalset="evalset-v3")
    base = reg.add_artifact("base", "llama-8b-instruct", "weights-of-base-model-v1")
    adapter = reg.add_artifact("adapter", "support-lora-r16", "adapter-weights-run-17", base=base)
    tok = reg.add_artifact("tokenizer", "tokenizer.json", "tokenizer-v1")
    tmpl = reg.add_artifact("template", "chat_template", "<|user|>{x}<|assistant|>")
    sysp = reg.add_artifact("prompt", "system_prompt", "You are a support assistant. Answer in JSON.")
    fields = dict(base=base, adapter=adapter, tokenizer=tok, template=tmpl, system_prompt=sysp,
                  decoding={"temperature": 0.2, "top_p": 0.9, "max_tokens": 400}, quantization="int4-group32", engine="serving-engine==0.6.1",
                  data_version="train-2026-11")
    b1 = reg.add_bundle(**fields)
    print("5a. Change ONE thing and the bundle id changes. A name like 'support-model-v3' would not notice any of these.\n")
    print(f"{'change':<62}{'bundle id':>14}")
    print(f"{'baseline bundle':<62}{b1:>14}")
    variants = [
        ("chat template: one extra space", {"template": reg.add_artifact("template", "chat_template", "<|user|> {x}<|assistant|>")}),
        ("system prompt: trailing sentence added", {"system_prompt": reg.add_artifact("prompt", "system_prompt", "You are a support assistant. Answer in JSON. Be brief.")}),
        ("decoding: temperature 0.2 -> 0.7", {"decoding": {"temperature": 0.7, "top_p": 0.9, "max_tokens": 400}}),
        ("quantization: int4-group32 -> int8", {"quantization": "int8"}),
        ("engine: 0.6.1 -> 0.6.2 (patch release)", {"engine": "serving-engine==0.6.2"}),
        ("adapter: retrained (run-18)", {"adapter": reg.add_artifact("adapter", "support-lora-r16", "adapter-weights-run-18", base=base)}),
    ]
    ids = {}
    for label, delta in variants:
        ids[label] = reg.add_bundle(**{**fields, **delta})
        print(f"{label:<62}{ids[label]:>14}")
    print(f"\n{'same fields, rebuilt tomorrow':<62}{reg.add_bundle(**fields):>14}   (identical: the id depends only on content)")

    print("\n5b. Promotion rules: the evidence must match the exact bundle, on the current evaluation set, with a PASS verdict.\n")
    reg.add_eval(b1, "PASS", "evalset-v3")
    print("  champion = baseline bundle:", reg.promote("champion", b1))
    cand = ids["adapter: retrained (run-18)"]
    t = ids["chat template: one extra space"]
    q = ids["quantization: int4-group32 -> int8"]
    wrong_base = reg.add_bundle(**{**fields, "base": reg.add_artifact("base", "llama-8b-instruct", "weights-of-base-model-v2")})
    reg.add_eval(t, "PASS", "evalset-v2")                   # evaluated on an old evaluation set
    reg.add_eval(q, "FAIL", "evalset-v3", "retention slice -0.10")
    reg.add_eval(wrong_base, "PASS", "evalset-v3")
    reg.add_eval(cand, "PASS", "evalset-v3")
    cases = [("candidate with no evaluation report (system-prompt change)", ids["system prompt: trailing sentence added"]),
             ("template change evaluated on the OLD evaluation set", t),
             ("quantised build whose gate verdict is FAIL", q),
             ("new base weights but the old adapter", wrong_base),
             ("retrained adapter, PASS on the current evaluation set", cand)]
    for label, bid in cases:
        ok, why = reg.promote("champion", bid)
        print(f"  {label:<58} -> {'PROMOTED' if ok else 'REFUSED '}  {'' if ok else why}")
    print("\n5c. Rollback is an alias move, recorded with a reason (it works only because 'previous' still exists and is deployable).")
    reg.rollback("champion", "canary guardrail: schema-failure rate +2.1 points")
    print(f"  champion now = {reg.alias['champion']} (baseline = {b1}); previous = {reg.alias['previous']}\n")
    print(f"  {'#':<4}{'event':<64}{'detail'}")
    for n, what, why in reg.log:
        print(f"  {n:<4}{what:<64}{why}")
    print("\nOllama tags such as 'llama3.2:latest' are mutable pointers (alias); the digest is the immutable identity. Part 8 prints both for your models.")


# ======================================================================================================================
# PART 6 — Canary releases: detection time, harm and false rollbacks
# ======================================================================================================================
def binom(n, p, rng):
    """Exact Binomial(n, p) draw by geometric skipping (fast when p is small)."""
    if p <= 0:
        return 0
    if p >= 1:
        return n
    lq, c, pos = math.log(1 - p), 0, -1
    while True:
        pos += int(math.log(1 - rng.random()) / lq) + 1
        if pos >= n:
            return c
        c += 1


def canary_trial(f, p0, p1, rng, rps=20, minutes=60, min_n=200, zcrits=(2.33, 3.5)):
    per_min = rps * 60
    nc_min = max(1, round(per_min * f))
    nb_min = per_min - nc_min
    nc = kc = nb = kb = 0
    hit = {z: None for z in zcrits}
    for m in range(1, minutes + 1):
        nc += nc_min
        kc += binom(nc_min, p1, rng)
        nb += nb_min
        kb += binom(nb_min, p0, rng)
        if nc >= min_n:
            pool = (kc + kb) / (nc + nb)
            se = math.sqrt(pool * (1 - pool) * (1 / nc + 1 / nb))
            z = (kc / nc - kb / nb) / se if se > 0 else 0.0
            for zc in zcrits:
                if hit[zc] is None and z > zc:
                    hit[zc] = (m, nc)
    return hit, nc_min


def part6():
    banner("PART 6 — Canary release: how long to notice, how many users are hurt, how often do we roll back for nothing? (simulation)")
    print("Traffic ASSUMED at 20 requests/s. Baseline guardrail-failure rate 4.0% (schema failure, timeout, refusal, thumbs-down). "
          "A candidate serves a fraction f of traffic;\nevery minute we run a one-sided two-proportion test (candidate vs. the champion's traffic) once the canary has >= 200 requests. "
          "300 simulated releases per cell.\n")
    p0 = 0.04
    zc = (2.33, 3.5)
    for label, p1 in (("NO real defect (candidate identical to champion)", 0.04), ("MILD defect: failure rate 4% -> 6%", 0.06), ("SEVERE defect: failure rate 4% -> 12%", 0.12)):
        print(label)
        print(f"{'canary fraction':>16}{'canary req/min':>16}" + "".join(f"{'z>' + str(z) + ': P(rollback)':>20}{'median min':>12}" for z in zc) + f"{'extra failures seen by canary users':>38}")
        for f in (0.01, 0.05, 0.20, 0.50):
            rng = random.Random(int(f * 1000) + int(p1 * 1000))
            trials = [canary_trial(f, p0, p1, rng, zcrits=zc) for _ in range(300)]
            cells = []
            for z in zc:
                hits = [h[z] for h, _ in trials if h[z] is not None]
                cells.append((len(hits) / len(trials), pct([m for m, _ in hits], .5) if hits else float("nan")))
            # users hurt: canary requests served until rollback (z=2.33 rule; whole hour if never rolled back) x extra failure probability
            harm = mean(((h[zc[0]][1] if h[zc[0]] else nc_min * 60) * (p1 - p0)) for h, nc_min in trials)
            print(f"{f:>16.0%}{trials[0][1]:>16}" + "".join(f"{c[0]:>20.0%}{('-' if c[1] != c[1] else format(c[1], '.0f')):>12}" for c in cells) + f"{harm:>38.0f}")
        print()
    print(f"A mild defect that slips past a canary and then ships to 100% of traffic costs 2 points x {20 * 3600:,} requests/hour = {int(0.02 * 20 * 3600):,} extra failures per hour, "
          "so 'harm' above is only the cost of the test itself.\n")
    print("Rule of three: if a canary sees ZERO failures in n requests, the 95% upper bound on the failure rate is about 3/n.")
    print(f"{'canary requests':>16}{'upper bound':>13}   rare event that would likely be missed")
    for n in (100, 300, 1000, 3000):
        print(f"{n:>16}{3 / n:>13.2%}   anything rarer than 1 in {int(n / 3)}")
    print("\nReading: a 1% canary sees too few requests to catch a mild defect inside an hour and, with a loose threshold checked every minute, a no-defect release gets "
          "rolled back more often than the nominal 1% per look (peeking). A stricter threshold fixes false rollbacks but delays real detection. Use shadow traffic or "
          "offline replay for rare failures, and keep slice-level guardrails (Lesson 26) in the canary.")


# ======================================================================================================================
# PART 7 — Rollback readiness
# ======================================================================================================================
def part7():
    banner("PART 7 — Rollback readiness: can we actually go back, and how long does it take? (real code, toy data; times ASSUMED)")
    releases = {
        "R5": {"model": "bundle-b5", "prompt": "prompt-v10", "embedder": "emb-e2", "index": "idx-i7", "memory_schema": "mem-s2"},
        "R6": {"model": "bundle-b6", "prompt": "prompt-v11", "embedder": "emb-e3", "index": "idx-i8", "memory_schema": "mem-s2"},
        "R7": {"model": "bundle-b7", "prompt": "prompt-v12", "embedder": "emb-e3", "index": "idx-i9", "memory_schema": "mem-s3"},
    }
    index_built_with = {"idx-i7": "emb-e2", "idx-i8": "emb-e3", "idx-i9": "emb-e3"}
    restore_cost = {"model": "load weights from registry (see 7b)", "prompt": "git revert, minutes", "index": "re-embed and rebuild: ~3 h (ASSUMED)",
                    "memory_schema": "restore from backup: ~40 min (ASSUMED)"}
    scenarios = {
        "A  disciplined: keep previous model + index, snapshot before migration": dict(
            store={"bundle-b5", "bundle-b6", "bundle-b7", "prompt-v10", "prompt-v11", "prompt-v12", "idx-i7", "idx-i8", "idx-i9", "emb-e2", "emb-e3"},
            backups={"mem-s2"}),
        "B  cost-cutting: only the latest index is kept": dict(
            store={"bundle-b5", "bundle-b6", "bundle-b7", "prompt-v10", "prompt-v11", "prompt-v12", "idx-i9", "emb-e2", "emb-e3"}, backups={"mem-s2"}),
        "C  irreversible memory-schema migration, no backup": dict(
            store={"bundle-b5", "bundle-b6", "bundle-b7", "prompt-v10", "prompt-v11", "prompt-v12", "idx-i7", "idx-i8", "idx-i9", "emb-e2", "emb-e3"}, backups=set()),
        "D  keep only the last two bundles and the latest index": dict(
            store={"bundle-b6", "bundle-b7", "prompt-v10", "prompt-v11", "prompt-v12", "idx-i9", "emb-e3"}, backups={"mem-s2"}),
    }

    def blockers(current, target, st):
        cur, tgt = releases[current], releases[target]
        out = []
        for comp in ("model", "prompt", "index", "embedder"):
            if tgt[comp] not in st["store"]:
                out.append((comp, f"{tgt[comp]} is no longer stored", restore_cost.get(comp, "re-create")))
        if tgt["index"] in st["store"] and index_built_with[tgt["index"]] != tgt["embedder"]:
            out.append(("index", f"{tgt['index']} was built with {index_built_with[tgt['index']]}, release needs {tgt['embedder']}", restore_cost["index"]))
        if cur["memory_schema"] != tgt["memory_schema"] and tgt["memory_schema"] not in st["backups"]:
            out.append(("memory_schema", f"state is {cur['memory_schema']}, target needs {tgt['memory_schema']} and no backup exists", "NOT RECOVERABLE without data loss"))
        return out

    print("7a. Dependency check: roll back production from R7 to an earlier release. R6 = previous. R5 used a different embedding model (emb-e2) and index.\n")
    for name, st in scenarios.items():
        print(name)
        for target in ("R6", "R5"):
            bl = blockers("R7", target, st)
            if not bl:
                print(f"    R7 -> {target}: possible; every component exists and is compatible")
            else:
                print(f"    R7 -> {target}: BLOCKED")
                for comp, why, fix in bl:
                    print(f"        - {comp:<14}{why}  [{fix}]")
        print()

    print("7b. Time to recover = detect + decide + execute. Execute depends on whether the old version is already serving or must be loaded (bandwidths ASSUMED).")
    print(f"{'model':<22}{'old version kept warm':>24}{'cold, local NVMe 2 GB/s':>26}{'cold, network disk 0.25 GB/s':>30}{'pull from registry 0.1 GB/s':>30}")
    detect_manual, decide_manual = 8.0, 10.0   # minutes (ASSUMED: alert fires on a 5-minute window; human decides)
    detect_auto, decide_auto = 5.0, 0.0
    for label, gb in (("8B 4-bit (4.5 GB)", 4.5), ("8B fp16 (16 GB)", 16.0), ("70B fp16 (141 GB)", 141.0)):
        warm = 0.5
        cells = [warm] + [gb / bw / 60 + 1.0 for bw in (2.0, 0.25, 0.1)]   # +1 min for engine start and warm-up
        print(f"{label:<22}" + "".join(f"{detect_manual + decide_manual + c:>{w}.1f} min" for c, w in zip(cells, (20, 22, 26, 26))))
    print(f"\nTotals above use manual detection ({detect_manual:.0f} min) and decision ({decide_manual:.0f} min). With an automated guardrail rollback "
          f"({detect_auto:.0f} min detection, no human decision) the warm-standby row becomes about {detect_auto + decide_auto + 0.5:.1f} minutes.")
    print("For the small model the human loop (detect + decide) is 18 of 19 minutes; storage speed only dominates for very large weights. Automate the trigger first.")
    print("Reading: the fast rollback is the one prepared in advance: previous version still deployed (blue/green) or its weights on local disk, "
          "its index and state restorable, and an automated trigger. The slow ones are decided by storage and bandwidth choices you made months earlier.")


# ======================================================================================================================
# PART 8 — Your machine (Ollama)
# ======================================================================================================================
def http_json(path, payload=None, timeout=300):
    data = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(OLLAMA_URL + path, data, {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def gen(model, prompt, num_predict=48, keep_alive="5m"):
    t0 = time.time()
    r = http_json("/api/generate", {"model": model, "prompt": prompt, "stream": False, "keep_alive": keep_alive,
                                    "options": {"temperature": 0, "seed": 1, "num_predict": num_predict}})
    r["_wall"] = time.time() - t0
    return r


def decode_tps(r):
    return r.get("eval_count", 0) / (r.get("eval_duration", 1) / 1e9)


def prefill_tps(r):
    return r.get("prompt_eval_count", 0) / (r.get("prompt_eval_duration", 1) / 1e9)


def probe_model(model, rounds=2):
    print(f"\n--- {model} ---")
    # 1. cold vs warm start. An empty request with keep_alive 0 unloads the model; the next request must load it again.
    http_json("/api/generate", {"model": model, "keep_alive": 0}, timeout=120)
    time.sleep(1.0)
    cold = gen(model, "Name three colours.")
    warm = gen(model, "Name three fruits.")
    print(f"cold start: load {cold.get('load_duration', 0) / 1e9:6.2f} s  | first request wall {cold['_wall']:6.2f} s")
    print(f"warm      : load {warm.get('load_duration', 0) / 1e9:6.2f} s  | first request wall {warm['_wall']:6.2f} s    "
          f"(cold-start penalty ~{cold['_wall'] - warm['_wall']:.1f} s)")
    # 2. decode and prefill speed
    short = [gen(model, f"Explain in two sentences why the sky is blue. (variant {i})") for i in range(2)]
    sentence = "The quick brown fox jumps over the lazy dog while the cat watches from the old stone wall. "
    longs = [gen(model, f"[doc {i}] " + sentence * 40 + "\nQuestion: in one sentence, what animals appear above?", num_predict=24) for i in range(2)]
    print(f"decode speed : {mean(decode_tps(r) for r in short):6.1f} tokens/s")
    print(f"prefill speed: {mean(prefill_tps(r) for r in longs):6.1f} tokens/s  (prompts of ~{longs[0].get('prompt_eval_count', 0)} tokens; time to first token ~ "
          f"{mean((r.get('load_duration', 0) + r.get('prompt_eval_duration', 0)) / 1e9 for r in longs):.2f} s)")
    # 3. concurrency: c requests at once, aggregate tokens/s over wall-clock time
    print(f"\n{'concurrent requests':>20}{'aggregate tokens/s':>20}{'mean latency s':>16}{'vs. 1 request':>15}")
    base_rate = None
    for c in (1, 2, 4):
        rates, lats = [], []
        for rd in range(rounds):
            results = [None] * c

            def work(k):
                results[k] = gen(model, f"Write a short tip about topic number {rd}-{k}: sleep, focus, or exercise.", num_predict=48)
            ths = [threading.Thread(target=work, args=(k,)) for k in range(c)]
            t0 = time.time()
            [t.start() for t in ths]
            [t.join() for t in ths]
            wall = time.time() - t0
            rates.append(sum(r.get("eval_count", 0) for r in results) / wall)
            lats.append(mean(r["_wall"] for r in results))
        rate = mean(rates)
        base_rate = base_rate or rate
        print(f"{c:>20}{rate:>20.1f}{mean(lats):>16.2f}{rate / base_rate:>14.2f}x")


def part8(models):
    banner(f"PART 8 — Serving on YOUR machine: {', '.join(models)}")
    tags = {m["name"]: m for m in http_json("/api/tags", timeout=10).get("models", [])}
    print("Installed models: the tag is a movable pointer, the digest is the identity of the weights.\n")
    print(f"{'tag':<34}{'digest (first 12)':<20}{'size GB':>9}  modified")
    for name, m in sorted(tags.items()):
        print(f"{name:<34}{m.get('digest', '')[:12]:<20}{m.get('size', 0) / 1e9:>9.1f}  {m.get('modified_at', '')[:19]}")
    for m in models:
        probe_model(m)
    print("\nQuestions to answer from YOUR numbers: how long is a cold start compared with a request, and what does that mean for keep-alive and scale-to-zero? "
          "Does aggregate throughput rise with concurrency (batching at work) or does latency just rise (the server serialises or you ran out of memory)? "
          "Is prefill faster per token than decode, and what does that say about long prompts? Which of your tags could silently change under you?")


def main():
    ap = argparse.ArgumentParser(description="Model serving, versioning and rollback lab")
    ap.add_argument("--no-llm", action="store_true", help="skip Part 8 (Ollama)")
    ap.add_argument("--models", help="comma-separated Ollama chat models for Part 8 (default: the two smallest installed)")
    args = ap.parse_args()
    part1()
    part2()
    part3()
    part4()
    part5()
    part6()
    part7()
    if args.no_llm:
        return
    try:
        tags = http_json("/api/tags", timeout=5).get("models", [])
    except (urllib.error.URLError, TimeoutError, OSError):
        print("\n[!] Ollama not reachable — skipping Part 8.")
        return
    chat = sorted((m for m in tags if m.get("size", 0) < 20e9 and not any(h in m["name"].lower() for h in EMBED_HINTS)), key=lambda m: m.get("size", 0))
    models = [m.strip() for m in args.models.split(",")] if args.models else [m["name"] for m in chat[:2]]
    if not models:
        print("\n[!] No chat model installed — `ollama pull qwen2.5:7b`, then re-run Part 8.")
        return
    try:
        part8(models)
    except (urllib.error.URLError, TimeoutError, OSError) as e:
        print(f"\n[!] Part 8 failed: {e}")


if __name__ == "__main__":
    main()
