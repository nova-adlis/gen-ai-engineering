#!/usr/bin/env python3
"""
Lab W5-D3: LoRA, QLoRA, PEFT and adapters
=========================================

OBJECTIVE
---------
Full fine-tuning updates every weight and needs gradients and optimiser state for all of them. Parameter-efficient
fine-tuning (PEFT) freezes the base model and trains a small add-on. LoRA writes the update to a weight matrix as a
product of two thin matrices; QLoRA also stores the frozen base in 4 bits. This lab does the arithmetic and the math
yourself, in pure Python.

  Part 1  Parameters and memory   a 7B-class model: trainable parameters, memory for full fine-tuning vs LoRA vs QLoRA
  Part 2  LoRA math (toy)         low-rank update trained by gradient descent: rank, alpha, data size, how far weights move
  Part 3  Merge and swap          merging an adapter equals running it unmerged; many adapters on one base
  Part 4  Quantisation (toy)      block-wise 4-bit and 8-bit storage of weights: error and bits per weight
  Part 5  (Ollama, optional)      YOUR installed models: parameters, quantisation and effective bits per weight

WHAT YOU SHOULD LEARN
---------------------
* LoRA: W' = W + (alpha / r) * B @ A, with B (d_out x r) initialised to zero and A (r x d_in) random, so training starts
  exactly at the base model. Only A and B are trained: r * (d_in + d_out) numbers per adapted matrix.
* The big memory items in full fine-tuning are gradients and optimiser state per trainable parameter; LoRA removes them
  for the frozen base. QLoRA also shrinks the frozen base to about 4 bits. Activations are NOT removed (not modelled here).
* Rank is capacity: it must be at least the 'intrinsic rank' of the change you need, and extra rank can fit noise.
  alpha / r scales the update (it acts like a learning-rate multiplier), it does not add capacity.
* An adapter can be merged into the base for serving with no extra latency, or kept separate and swapped per task.
* 4-bit storage loses precision; block-wise scaling and well-chosen levels keep the error manageable.

HONESTY NOTE
------------
Part 1 is exact arithmetic for a published-style 7B configuration, but it models only weights, gradients and optimiser
state (no activations, KV cache, framework overhead or fragmentation), so real needs are higher. Part 2 is a TOY: a
single linear layer with a synthetic target change and noisy samples; it shows why low rank can help and when it
cannot, not how an LLM behaves. Part 3 checks identities on that toy. Part 4 uses synthetic Gaussian weights and
'NF4-style' levels that I built from normal quantiles: they are NOT the exact NF4 table. Part 5 reads your real
models; I could only test its plumbing against an in-process stand-in.

USAGE
-----
    python3 lora_lab.py --no-llm
    python3 lora_lab.py                 # + Part 5 (reads /api/tags from Ollama; no generation)
"""

import argparse
import json
import math
import os
import random
import re
import statistics
import urllib.error
import urllib.request

OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://localhost:11434")


def banner(t):
    print("\n" + "=" * 100 + f"\n{t}\n" + "=" * 100)


def mean(xs):
    xs = list(xs)
    return sum(xs) / len(xs)


# ---------------------------------------------------------------------------
# PART 1 — parameters and memory
# ---------------------------------------------------------------------------
# A Llama-2-7B-like configuration (multi-head attention, gated MLP).
CFG = dict(layers=32, d=4096, ffn=11008, vocab=32000)
GB = 1e9


def linear_shapes(cfg):
    """(name, d_in, d_out) of the linear maps inside ONE transformer layer."""
    d, f = cfg["d"], cfg["ffn"]
    return [("q_proj", d, d), ("k_proj", d, d), ("v_proj", d, d), ("o_proj", d, d),
            ("gate_proj", d, f), ("up_proj", d, f), ("down_proj", f, d)]


def total_params(cfg):
    per_layer = sum(i * o for _, i, o in linear_shapes(cfg))
    return cfg["layers"] * per_layer + 2 * cfg["vocab"] * cfg["d"]  # + input and output embeddings (norms ignored)


def lora_params(cfg, modules, r):
    return cfg["layers"] * sum(r * (i + o) for n, i, o in linear_shapes(cfg) if n in modules)


def part1():
    banner("PART 1 — Trainable parameters and memory for full fine-tuning, LoRA and QLoRA (7B-class model, arithmetic)")
    P = total_params(CFG)
    print(f"Model: {CFG['layers']} layers, d_model {CFG['d']}, ffn {CFG['ffn']}, vocab {CFG['vocab']}  ->  {P / 1e9:.2f}B parameters.\n")
    sets = {"q,v": {"q_proj", "v_proj"}, "q,k,v,o (attention)": {"q_proj", "k_proj", "v_proj", "o_proj"},
            "all linear": {n for n, _, _ in linear_shapes(CFG)}}
    print(f"{'adapted matrices':<22}{'rank':>5}{'trainable params':>18}{'% of model':>12}{'adapter file (fp16)':>21}")
    for name, mods in sets.items():
        for r in (8, 16, 64):
            n = lora_params(CFG, mods, r)
            print(f"{name:<22}{r:>5}{n:>18,}{100 * n / P:>11.3f}%{n * 2 / 1e6:>18.1f} MB")

    print("\nMemory for weights + gradients + optimiser state (Adam keeps two fp32 values per trainable parameter; activations NOT included):\n")
    adapter = lora_params(CFG, sets["all linear"], 16)
    bits_q = 4 + 8 / 64 + 32 / (64 * 256)  # 4-bit codes + 8-bit block scale per 64 + fp32 scale per 256 blocks ('double quantisation')
    rows = [("full fine-tune, bf16 + Adam fp32 states", 2, P * (2 + 8)),          # extra = gradients (2 B) + Adam m,v (8 B)
            ("full fine-tune + fp32 master weights", 2, P * (2 + 8 + 4)),
            ("LoRA (all linear, r=16), bf16 base", 2, adapter * (2 + 2 + 8 + 4)),  # adapter: weights, grads, Adam, fp32 master
            ("QLoRA (all linear, r=16), 4-bit base", bits_q / 8, adapter * (2 + 2 + 8 + 4))]
    print(f"{'setup':<44}{'base weights':>14}{'grads+optimiser':>17}{'total':>10}")
    for name, base_bytes, extra in rows:
        w, e = P * base_bytes / GB, extra / GB
        print(f"{name:<44}{w:>11.1f} GB{e:>14.1f} GB{w + e:>7.1f} GB")
    print(f"\n('4-bit base' uses {bits_q:.3f} bits per weight including quantisation constants.)")
    print("Reading the table: a 32 GB machine cannot hold the full fine-tuning rows even before activations; the LoRA row is dominated by the")
    print("frozen 16-bit base; QLoRA shrinks that part about 4x. Activation memory grows with batch size and sequence length and is reduced by")
    print("gradient checkpointing and smaller batches. Treat every number here as a lower bound.")
    print(f"\nServing many tasks: 20 task-specific FULL models = {20 * P * 2 / GB:.0f} GB of weights; one shared base + 20 adapters = "
          f"{(P * 2 + 20 * adapter * 2) / GB:.1f} GB (all-linear r=16 adapters, fp16).")
    return P, adapter


# ---------------------------------------------------------------------------
# PART 2 — LoRA math on a toy linear layer
# ---------------------------------------------------------------------------
def mm(A, B):
    Bt = list(zip(*B))
    return [[sum(a * b for a, b in zip(r, c)) for c in Bt] for r in A]


def tp(A):
    return [list(r) for r in zip(*A)]


def fro2(A):
    return sum(x * x for r in A for x in r)


def lincomb(A, B, a, b):
    return [[a * x + b * y for x, y in zip(ra, rb)] for ra, rb in zip(A, B)]


def make_task(rng, d, n, true_rank, sigma, signal=10.0):
    """Target change D (rank true_rank, ||D||_F^2 = signal) of a d x d layer; n noisy samples y = D x + noise, x ~ N(0, I)."""
    U = [[rng.gauss(0, 1) for _ in range(true_rank)] for _ in range(d)]
    V = [[rng.gauss(0, 1) for _ in range(true_rank)] for _ in range(d)]
    D = mm(U, tp(V))
    k = math.sqrt(signal / fro2(D))
    D = [[k * x for x in r] for r in D]
    X = [[rng.gauss(0, 1) for _ in range(d)] for _ in range(n)]
    Y = [[sum(D[o][i] * x[i] for i in range(d)) + rng.gauss(0, sigma) for o in range(d)] for x in X]
    Sxx = [[v / n for v in r] for r in mm(tp(X), X)]
    Sxy = [[v / n for v in r] for r in mm(tp(Y), X)]  # Sxy[o][i] = mean_s y_o x_i
    Syy = sum(sum(v * v for v in y) for y in Y) / n
    return dict(D=D, Sxx=Sxx, Sxy=Sxy, Syy=Syy, d=d, signal=signal)


def train_loss(t, dW):
    """mean over samples of 0.5 * ||dW x - y||^2, from the sufficient statistics."""
    q = sum(dW[o][i] * v for o, r in enumerate(mm(dW, t["Sxx"])) for i, v in enumerate(r))
    c = sum(dW[o][i] * t["Sxy"][o][i] for o in range(t["d"]) for i in range(t["d"]))
    return 0.5 * (q - 2 * c + t["Syy"])


def test_err(t, dW):
    """population excess error relative to the size of the true change: ||dW - D||^2 / ||D||^2 (x ~ N(0, I))."""
    return fro2(lincomb(dW, t["D"], 1, -1)) / t["signal"]


def fit_full(t, lr, steps):
    d = t["d"]
    dW = [[0.0] * d for _ in range(d)]
    for _ in range(steps):
        G = lincomb(mm(dW, t["Sxx"]), t["Sxy"], 1, -1)
        dW = lincomb(dW, G, 1, -lr)
    return dW


def fit_lora(t, r, alpha, lr, steps, rng, record=()):
    """Train A (r x d) and B (d x r), B starting at zero, so the layer starts exactly at the base. dW = (alpha/r) B A."""
    d, s = t["d"], alpha / r
    A = [[rng.gauss(0, 1 / math.sqrt(d)) for _ in range(d)] for _ in range(r)]
    B = [[0.0] * r for _ in range(d)]
    curve = {}
    for step in range(1, steps + 1):
        dW = [[s * v for v in row] for row in mm(B, A)]
        G = lincomb(mm(dW, t["Sxx"]), t["Sxy"], 1, -1)
        dB = [[s * v for v in row] for row in mm(G, tp(A))]
        dA = [[s * v for v in row] for row in mm(tp(B), G)]
        B = lincomb(B, dB, 1, -lr)
        A = lincomb(A, dA, 1, -lr)
        if step in record:
            curve[step] = train_loss(t, [[s * v for v in row] for row in mm(B, A)])
    return A, B, s, curve


def part2():
    banner("PART 2 — LoRA math on a toy layer: rank, alpha, data size and how far the weights move (toy)")
    print("A 10x10 layer must change by D, a matrix of known rank (the 'task'). We see n noisy samples y = D x + noise (x ~ N(0, I)).")
    print("'test error' = ||dW - D||^2 / ||D||^2 on fresh data (0 = perfect). Full fine-tuning learns all 100 numbers of dW; LoRA learns")
    print("dW = (alpha/r) B A with r*(10+10) numbers. Plain gradient descent, 600 steps, mean of 6 random tasks.\n")
    d, sigma, steps = 10, 0.7, 600
    for true_rank, n in ((2, 14), (2, 60), (6, 60)):
        print(f"True rank {true_rank}, {n} training samples, noise sigma {sigma}:")
        print(f"  {'method':<18}{'trainable':>10}{'train loss':>12}{'test error':>12}{'||dW||^2/||D||^2':>18}")
        res = {}
        for seed in range(6):
            rng = random.Random(100 * true_rank + seed)
            t = make_task(rng, d, n, true_rank, sigma)
            dW = fit_full(t, 0.15, steps)
            res.setdefault("full fine-tune", []).append((train_loss(t, dW), test_err(t, dW), fro2(dW) / t["signal"]))
            for r in (1, 2, 4, 6):
                A, B, s, _ = fit_lora(t, r, alpha=r, lr=0.15, steps=steps, rng=random.Random(seed))
                dW = [[s * v for v in row] for row in mm(B, A)]
                res.setdefault(f"LoRA r={r}", []).append((train_loss(t, dW), test_err(t, dW), fro2(dW) / t["signal"]))
        for name, rows in res.items():
            params = d * d if name.startswith("full") else int(name.split("=")[1]) * 2 * d
            print(f"  {name:<18}{params:>10}{mean(x[0] for x in rows):>12.3f}{mean(x[1] for x in rows):>12.3f}{mean(x[2] for x in rows):>18.2f}")
        print()
    print("Read each block: with few samples the full update fits the noise (lowest train loss, worst test error, largest movement from the")
    print("base) and the smallest ranks win because they cannot; with 60 samples the best rank is the one that matches the true rank (and")
    print("ranks below it underfit: they cannot represent the change). Real LLM layers are 4096 wide: a rank of 8-64 is a tiny fraction of")
    print("the full matrix. It works when the needed change is low-dimensional, which must be checked on a validation set, not assumed.")

    print("\n2b  alpha scales the update (r=4, same learning rate): training loss after N steps (true rank 4, 60 samples)\n")
    print(f"{'alpha':>7}{'alpha/r':>9}{'step 20':>10}{'step 100':>10}{'step 400':>10}")
    for alpha in (1, 4, 16, 64):
        cur = [fit_lora(make_task(random.Random(900 + sd), d, 60, 4, sigma), 4, alpha, 0.05, 400, random.Random(sd), record=(20, 100, 400))[3]
               for sd in range(6)]
        vals = [mean(c[k] for c in cur) for k in (20, 100, 400)]
        print(f"{alpha:>7}{alpha / 4:>9.2f}" + "".join(f"{v:>10.3f}" if math.isfinite(v) else f"{'diverged':>10}" for v in vals))
    print("\nSame rank, same data: larger alpha/r means faster early progress (like a bigger learning rate) and, if pushed too far, instability.")
    print("alpha does not add capacity. Common practice sets alpha near r or 2r and tunes the learning rate; check your library's defaults.")


# ---------------------------------------------------------------------------
# PART 3 — merging and swapping adapters
# ---------------------------------------------------------------------------
def part3(P, adapter):
    banner("PART 3 — Merge an adapter into the base, or keep it separate and swap (checks on the toy layer)")
    d = 10
    rng = random.Random(5)
    base = [[rng.gauss(0, 1) for _ in range(d)] for _ in range(d)]
    tasks = {}
    for name, tr_ in (("task A", 2), ("task B", 3), ("task C", 1)):
        t = make_task(rng, d, 60, tr_, 0.3)
        A, B, s, _ = fit_lora(t, 4, 4, 0.15, 500, rng)
        tasks[name] = (t, A, B, s)
    xs = [[rng.gauss(0, 1) for _ in range(d)] for _ in range(50)]

    def run(W, x):
        return [sum(W[o][i] * x[i] for i in range(d)) for o in range(d)]

    print(f"{'adapter':<10}{'merged vs. unmerged: max |difference|':>40}{'base alone':>14}{'with its adapter':>18}")
    for name, (t, A, B, s) in tasks.items():
        dW = [[s * v for v in row] for row in mm(B, A)]
        merged = lincomb(base, dW, 1, 1)
        worst = 0.0
        for x in xs:
            y_merged = run(merged, x)
            Ax = [sum(A[k][i] * x[i] for i in range(d)) for k in range(len(A))]
            y_lora = [a + s * sum(B[o][k] * Ax[k] for k in range(len(A))) for o, a in enumerate(run(base, x))]
            worst = max(worst, max(abs(p - q) for p, q in zip(y_merged, y_lora)))
        print(f"{name:<10}{worst:>40.2e}{test_err(t, [[0.0] * d for _ in range(d)]):>14.3f}{test_err(t, dW):>18.3f}")
    print("('base alone' / 'with its adapter' are the test error of each task: the adapter removes most of it.)\n")
    print("Merged = one matrix, the same speed as the base. Unmerged = two extra thin multiplications per adapted matrix, but you can switch")
    print("tasks by loading a different small file.\n")

    print("Applying a task's adapter to the OTHER tasks (test error of the row's adapter on the column's task; 1.000 = same as no adapter, above 1 = worse):")
    print(f"{'':<10}" + "".join(f"{n:>10}" for n in tasks))
    for n1, (_, A1, B1, s1) in tasks.items():
        dW1 = [[s1 * v for v in row] for row in mm(B1, A1)]
        print(f"{n1:<10}" + "".join(f"{test_err(t2, dW1):>10.3f}" for _, (t2, _, _, _) in tasks.items()))
    both = lincomb([[tasks['task A'][3] * v for v in r] for r in mm(tasks['task A'][2], tasks['task A'][1])],
                   [[tasks['task B'][3] * v for v in r] for r in mm(tasks['task B'][2], tasks['task B'][1])], 1, 1)
    print(f"\nMerging two adapters by adding them (A + B): error on task A {test_err(tasks['task A'][0], both):.3f}, on task B {test_err(tasks['task B'][0], both):.3f}")
    print("Each adapter fixes its own task and leaves the others no better, here worse than no adapter at all; adding two together fixes")
    print("neither. Real adapters on related tasks overlap more than these random ones, so interference varies; check merged adapters on every task.")
    print(f"\nStorage (7B-class, all-linear r=16 adapters in fp16): one adapter {adapter * 2 / 1e6:.0f} MB vs. a full fp16 model {P * 2 / GB:.1f} GB "
          f"({adapter / P:.2%} of the size).")


# ---------------------------------------------------------------------------
# PART 4 — quantisation (toy)
# ---------------------------------------------------------------------------
def nf_levels(bits):
    """'NF4-style' levels: quantiles of a standard normal, rescaled to [-1, 1]. NOT the exact NF4 table."""
    n = 2 ** bits
    nd = statistics.NormalDist()
    q = [nd.inv_cdf((i + 0.5) / n) for i in range(n)]
    m = max(abs(x) for x in q)
    return [x / m for x in q]


def uniform_levels(bits):
    n = 2 ** bits
    return [-1 + 2 * i / (n - 1) for i in range(n)]


def quantize(w, levels, block):
    """Block-wise absmax scaling, then snap each value to the nearest level."""
    out = []
    for s in range(0, len(w), block):
        b = w[s:s + block]
        scale = max(abs(x) for x in b) or 1.0
        out += [scale * min(levels, key=lambda l: abs(l - x / scale)) for x in b]
    return out


def part4():
    banner("PART 4 — Quantising frozen weights: error vs. bits (toy; Gaussian weights, 64-weight blocks, 128x128 matrix)")
    rng = random.Random(11)
    n = 128
    W = [rng.gauss(0, 0.02) for _ in range(n * n)]
    xs = [[rng.gauss(0, 1) for _ in range(n)] for _ in range(20)]

    def out_err(Wq):
        e = tot = 0.0
        for x in xs:
            for o in range(n):
                y = sum(W[o * n + i] * x[i] for i in range(n))
                yq = sum(Wq[o * n + i] * x[i] for i in range(n))
                e += (y - yq) ** 2
                tot += y * y
        return math.sqrt(e / tot)

    fmts = [("8-bit uniform", uniform_levels(8), 8), ("4-bit uniform", uniform_levels(4), 4), ("4-bit NF4-style", nf_levels(4), 4),
            ("3-bit NF-style", nf_levels(3), 3), ("2-bit NF-style", nf_levels(2), 2)]
    print(f"{'format':<18}{'bits/weight incl. scale':>25}{'weight RMSE / std':>20}{'relative output error':>24}")
    sd = statistics.pstdev(W)
    for name, lv, bits in fmts:
        Wq = quantize(W, lv, 64)
        rmse = math.sqrt(mean((a - b) ** 2 for a, b in zip(W, Wq))) / sd
        print(f"{name:<18}{bits + 32 / 64:>25.2f}{rmse:>20.3f}{out_err(Wq):>24.3f}")
    print(f"\nWith 'double quantisation' (8-bit block scales, one fp32 scale per 256 blocks) a 4-bit format costs {4 + 8 / 64 + 32 / (64 * 256):.3f} bits per weight.")
    print("Block-wise scaling keeps one outlier from ruining the whole tensor; levels spaced like the weight distribution (NF-style) beat evenly")
    print("spaced ones at the same bit width. In QLoRA the frozen base is stored this way, dequantised on the fly, and the 16-bit adapter learns")
    print("on top. Quantisation error is a property of the base; always evaluate the quantised + adapted model, not the 16-bit one.")


# ---------------------------------------------------------------------------
# PART 5 — your installed models
# ---------------------------------------------------------------------------
def http_json(path, payload=None, timeout=60):
    data = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(OLLAMA_URL + path, data, {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def parse_params(s):
    m = re.match(r"\s*([\d.]+)\s*([KMBT]?)", s or "", re.I)
    if not m:
        return None
    return float(m.group(1)) * {"": 1, "K": 1e3, "M": 1e6, "B": 1e9, "T": 1e12}[m.group(2).upper()]


def part5():
    banner("PART 5 — Your installed Ollama models: parameters, quantisation and effective bits per weight (reads /api/tags only)")
    models = http_json("/api/tags").get("models", [])
    print(f"{'model':<34}{'parameters':>12}{'quantisation':>14}{'file size':>12}{'bits / weight':>15}")
    for m in sorted(models, key=lambda m: m.get("size", 0)):
        det = m.get("details", {}) or {}
        p = parse_params(det.get("parameter_size", ""))
        bits = f"{m['size'] * 8 / p:.2f}" if p else "?"
        print(f"{m['name'][:33]:<34}{det.get('parameter_size', '?'):>12}{det.get('quantization_level', '?'):>14}{m['size'] / GB:>9.2f} GB{bits:>15}")
    print("\nbits/weight = file bytes * 8 / parameters (includes embeddings, scales and metadata, so it reads a little above the nominal width).")
    print("Compare with Part 4: a 4-bit file is about 4.5-5 bits per weight. This is the frozen base of a QLoRA run on your machine, in a")
    print("different (GGUF) format: it tells you what a quantised base costs, not that Ollama can train it.")
    print("\nTo SERVE an adapter trained elsewhere, a Modelfile can name a base and an adapter (check the current Ollama import documentation;")
    print("the adapter must have been trained on exactly that base model):")
    print("    FROM <base model>\n    ADAPTER ./my-adapter\n    PARAMETER temperature 0")


def main():
    ap = argparse.ArgumentParser(description="LoRA / QLoRA lab")
    ap.add_argument("--no-llm", action="store_true", help="skip Part 5 (Ollama)")
    args = ap.parse_args()
    P, adapter = part1()
    part2()
    part3(P, adapter)
    part4()
    if args.no_llm:
        return
    try:
        part5()
    except (urllib.error.URLError, TimeoutError, OSError) as e:
        print(f"\n[!] Ollama not reachable — skipping Part 5 ({e}).")


if __name__ == "__main__":
    main()
