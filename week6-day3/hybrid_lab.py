#!/usr/bin/env python3
"""
Lab W6-D3: Hybrid architectures and trade-off matrices — simulate, compare, decide, and test the decision's stability
====================================================================================================================

OBJECTIVE
---------
You have levers (prompting, RAG, tools, fine-tuning, bigger/smaller models, routing, cascades). Real systems combine them. This lab builds a
small, transparent SIMULATION of one workload so you can compare eight architectures on quality, latency and cost, turn the comparison into a
decision matrix, and then test whether the decision survives changed weights, changed volume and changed assumptions.

  Part 1  Workload + architectures   six kinds of request, eight architectures, measured quality by slice (simulation)
  Part 2  Cost, latency, maintenance monthly cost at 100k / 1M / 10M requests, cost per SUCCESS, maintenance hours (arithmetic on assumed prices)
  Part 3  Decision matrix            hard gates first, then weighted scores for three business profiles (real code, assumed inputs)
  Part 4  Is the decision stable?    weight perturbation (Monte Carlo), weight swing, rank reversal from min-max normalisation
  Part 5  Pareto frontier + volume   which options are dominated; where self-hosting and fine-tuning break even
  Part 6  Cascades and routers       how much a cheap-model-first cascade saves depends on the quality of the confidence signal
  Part 7  Compounding reliability    why a five-stage pipeline of 'pretty good' stages is not pretty good
  Part 8  (Ollama, optional)         a REAL two-model cascade on your machine using the model's own confidence (weak signal!)

WHAT YOU SHOULD LEARN
---------------------
* Each lever fixes one KIND of gap: facts -> retrieval, behaviour -> prompt/fine-tune, skill -> bigger/tuned model, action -> tools.
  A hybrid is a set of levers matched to the gaps that your workload actually has (Part 1 shows which slice each lever moves).
* Gates (must-haves such as data residency or latency) come BEFORE weighted scores; a weighted sum must never buy back a violated gate.
* Compare options on cost per SUCCESSFUL task and at your real volume; fixed costs and volume change the winner (Parts 2, 5).
* A decision is only as good as its stability: weights are opinions, so test how often the winner changes (Part 4).
* A cascade or router saves money only if its decision signal is informative; with an uninformative signal you pay for both models (Part 6).
* Pipelines multiply reliabilities and add latency: more components means more ways to fail (Part 7).

HONESTY NOTE
------------
This is a MODEL, not a measurement. Every number in the WORKLOAD, MODELS, PRICES, FEATURES and TIME_TO_SHIP tables is ASSUMED by me to be
plausible and internally consistent; none of them is a benchmark of any real model, provider, GPU or product. The simulated mechanisms (retrieval
supplies facts, tuning fixes format and narrow skill, tools enable actions, larger models raise the skill ceiling) are the conceptual rules
from Weeks 3-6; the numbers are not. Change them and re-run: the point is to see which conclusions are robust and which flip. Success draws share
one random number per request across architectures (common random numbers), which makes comparisons smooth but assumes that a request that is
hard for one model tends to be hard for others. Part 8 is the only part that measures a real system; I could only test its plumbing against an
in-process stand-in, so your run produces the first real numbers.

USAGE
-----
    python3 hybrid_lab.py --no-llm
    python3 hybrid_lab.py                               # + Part 8 (the two smallest installed chat models)
    python3 hybrid_lab.py --models llama3.2:3b,qwen2.5:7b
"""

import argparse
import json
import math
import os
import random
import re
import time
import urllib.error
import urllib.request

OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://localhost:11434")
EMBED_HINTS = ("embed", "bge", "minilm", "mxbai", "arctic", "nomic", "e5", "gte", "rerank")


def banner(t):
    print("\n" + "=" * 118 + f"\n{t}\n" + "=" * 118)


def mean(xs):
    xs = list(xs)
    return sum(xs) / len(xs) if xs else float("nan")


def pct(xs, q):
    xs = sorted(xs)
    k = (len(xs) - 1) * q
    lo, hi = int(math.floor(k)), int(math.ceil(k))
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)


def logistic(x):
    return 1.0 / (1.0 + math.exp(-x))


# ======================================================================================================================
# ASSUMED world: workload, models, prices, fixed costs. Edit these and re-run.
# ======================================================================================================================
# Slice = (name, share, needs_fact, needs_format, needs_action, mean difficulty 0..1)
#   needs_fact   : answer depends on private, current documents (policy, product terms)  -> retrieval gap
#   needs_format : answer must follow a strict house template / schema                   -> behaviour gap
#   needs_action : answer requires a live lookup or an action (order status, refund)      -> action gap
#   difficulty   : how much model skill the reasoning needs                              -> skill gap
SLICES = [
    ("policy facts",   0.25, 1, 0, 0, 0.35),
    ("house format",   0.15, 0, 1, 0, 0.30),
    ("facts+format",   0.10, 1, 1, 0, 0.35),
    ("hard reasoning", 0.15, 0, 0, 0, 0.75),
    ("easy chat",      0.20, 0, 0, 0, 0.20),
    ("live actions",   0.15, 0, 0, 1, 0.40),
]
SLICE_NAMES = [s[0] for s in SLICES]

RETRIEVAL_RECALL = 0.88   # ASSUMED: share of fact questions where retrieval puts the needed passage in the prompt (Week 3-4)

# cap = skill ceiling; fmt = P(follows house format); rag = P(uses the retrieved passage correctly); param = P(fact right WITHOUT retrieval);
# tool = P(tool call correct); lat = seconds per model call; ft_boost = skill gain from fine-tuning on the narrow domain (not on hard reasoning).
MODELS = {
    "large (hosted)":    dict(cap=0.85, fmt=0.88, rag=0.93, param=0.25, tool=0.92, lat=2.2, hosted=True,  price_in=3e-6, price_out=15e-6, fewshot=True),
    "open-large (self)": dict(cap=0.80, fmt=0.85, rag=0.90, param=0.22, tool=0.88, lat=3.0, hosted=False, gpu_month=7000, gpu_cap=3_000_000, fewshot=True),
    "small-FT (self)":   dict(cap=0.55, fmt=0.97, rag=0.94, param=0.10, tool=0.82, lat=0.9, hosted=False, gpu_month=1800, gpu_cap=8_000_000, fewshot=False,
                              ft_boost=0.20),
}
TOK_BASE, TOK_FEWSHOT, TOK_RAG, TOK_TOOLS, TOK_OUT = 600, 900, 1500, 400, 250   # ASSUMED prompt/answer sizes
RAG_LAT, TOOL_LAT = 0.45, 1.4                                                    # ASSUMED seconds added by retrieval and by a tool round-trip
ACTION_CALL_FACTOR = 1.8                                                         # a tool round-trip re-sends the context: ~1.8x the model calls
LAT_SIGMA = 0.35                                                                 # lognormal spread of latency
RATE = 100.0                                                                     # ASSUMED $ per engineer-hour

# Fixed monthly features: infra $ + engineer hours per month (maintenance). ASSUMED.
FEATURES = {
    "prompt":    dict(infra=0,   hours=5),
    "rag":       dict(infra=600, hours=25),    # vector DB, ingestion, evaluation, re-indexing
    "tools":     dict(infra=200, hours=20),    # connectors, auth, schema upkeep, tool evals
    "finetune":  dict(infra=500, hours=30),    # amortised data+training ($6k/12) + re-evaluation and retraining
    "router":    dict(infra=100, hours=10),
    "cascade":   dict(infra=100, hours=10),
    "selfhost:small-FT (self)":   dict(infra=0, hours=15),
    "selfhost:open-large (self)": dict(infra=0, hours=25),
}
TIME_TO_SHIP = {"A": 1, "B": 4, "C": 8, "D": 14, "E": 16, "F": 14, "G": 12, "H": 18}   # ASSUMED weeks to a production-ready system

CFG = {  # a configuration = (model, uses retrieval, uses tools)
    "large":        ("large (hosted)", 0, 0),
    "large+rag":    ("large (hosted)", 1, 0),
    "large+tools":  ("large (hosted)", 0, 1),
    "C":            ("large (hosted)", 1, 1),
    "D":            ("small-FT (self)", 1, 1),
    "G":            ("open-large (self)", 1, 1),
    "small":        ("small-FT (self)", 0, 0),
    "small+rag":    ("small-FT (self)", 1, 0),
}
ROUTES = {  # router: slice -> config (the router is an intent classifier, accuracy ROUTER_ACC; errors go to a random other config)
    "policy facts": "large+rag", "house format": "small", "facts+format": "small+rag",
    "hard reasoning": "large", "easy chat": "small", "live actions": "large+tools",
}
ROUTER_ACC = 0.93
ARCHS = {
    "A": ("large, prompt + few-shot",         ("single", "large")),
    "B": ("large + RAG",                      ("single", "large+rag")),
    "C": ("large + RAG + tools",              ("single", "C")),
    "D": ("small fine-tuned + RAG + tools",   ("single", "D")),
    "E": ("cascade D -> C (hosted escalate)", ("cascade", "D", "C")),
    "F": ("router by intent (mixed models)",  ("router",)),
    "G": ("open large self-host + RAG + tools", ("single", "G")),
    "H": ("cascade D -> G (all in-house)",    ("cascade", "D", "G")),
}
DPRIME_DEFAULT, TAU_DEFAULT = 1.5, 0.0   # cascade confidence signal: separation between correct and wrong answers, and the escalation threshold


# ======================================================================================================================
# The simulator
# ======================================================================================================================
def make_workload(n, seed):
    """n requests. Each carries a slice, a difficulty, and fixed random draws shared by every architecture (common random numbers)."""
    rng = random.Random(seed)
    cum, acc = [], 0.0
    for s in SLICES:
        acc += s[1]
        cum.append(acc)
    reqs = []
    for _ in range(n):
        r = rng.random()
        si = next(i for i, c in enumerate(cum) if r <= c)
        d = min(1.0, max(0.0, rng.gauss(SLICES[si][5], 0.12)))
        reqs.append((si, d, rng.random(), rng.gauss(0, 1), rng.gauss(0, 1), rng.random(), rng.random()))
    return reqs   # (slice, difficulty, u_success, z_confidence, z_latency, u_route, u_misroute)


def p_success(cfg, si, d):
    model, rag, tools = cfg
    m = MODELS[model]
    _, _, fact, fmt, act, _ = SLICES[si]
    cap = m["cap"] + (m.get("ft_boost", 0.0) if SLICE_NAMES[si] != "hard reasoning" else 0.0)
    p = logistic(10.0 * (cap - d))                       # skill: logistic in (capability - difficulty)
    if fact:
        p *= RETRIEVAL_RECALL * m["rag"] if rag else m["param"]   # facts: retrieval supplies them, otherwise memory
    if fmt:
        p *= m["fmt"]                                    # behaviour: format compliance
    if act:
        p *= m["tool"] if tools else 0.0                 # action: impossible without tools
    return p


def call_cost_latency(cfg, si, zlat):
    model, rag, tools = cfg
    m = MODELS[model]
    act_tools = bool(SLICES[si][4] and tools)
    factor = ACTION_CALL_FACTOR if act_tools else 1.0
    tokens_in = TOK_BASE + (TOK_FEWSHOT if m["fewshot"] else 0) + (TOK_RAG if rag else 0) + (TOK_TOOLS if tools else 0)
    cost = (tokens_in * m["price_in"] + TOK_OUT * m["price_out"]) * factor if m["hosted"] else 0.0
    lat = (m["lat"] * factor + (RAG_LAT if rag else 0) + (TOOL_LAT if act_tools else 0)) * math.exp(LAT_SIGMA * zlat)
    return cost, lat


def features_of(cfgs, arch_kind):
    f = {"prompt"}
    for model, rag, tools in cfgs:
        if rag:
            f.add("rag")
        if tools:
            f.add("tools")
        if "ft_boost" in MODELS[model]:
            f.add("finetune")
        if not MODELS[model]["hosted"]:
            f.add("selfhost:" + model)
    if arch_kind == "router":
        f.add("router")
    if arch_kind == "cascade":
        f.add("cascade")
    return f


def simulate(arch_key, reqs, dprime=DPRIME_DEFAULT, tau=TAU_DEFAULT):
    name, spec = ARCHS[arch_key]
    kind = spec[0]
    ok = [0] * len(SLICES)
    cnt = [0] * len(SLICES)
    lats, hosted_cost, calls, esc = [], 0.0, {m: 0 for m in MODELS}, 0
    for si, d, u, zc, zl, ur, um in reqs:
        cnt[si] += 1
        if kind == "single":
            cfg = CFG[spec[1]]
            p = p_success(cfg, si, d)
            c, l = call_cost_latency(cfg, si, zl)
            success = u < p
            hosted_cost += c
            calls[cfg[0]] += 1
            lats.append(l)
        elif kind == "router":
            target = CFG[ROUTES[SLICE_NAMES[si]]]
            if ur > ROUTER_ACC:   # misroute: pick uniformly among the OTHER configs the router can emit
                others = [CFG[k] for k in sorted(set(ROUTES.values())) if CFG[k] != target]
                target = others[int(um * len(others)) % len(others)]
            p = p_success(target, si, d)
            c, l = call_cost_latency(target, si, zl)
            success = u < p
            hosted_cost += c
            calls[target[0]] += 1
            lats.append(l + 0.1)   # ASSUMED 100 ms for the classifier
        else:  # cascade
            cfg1, cfg2 = CFG[spec[1]], CFG[spec[2]]
            p1 = p_success(cfg1, si, d)
            s1 = u < p1
            conf = (dprime / 2.0 if s1 else -dprime / 2.0) + zc   # confidence signal: higher when the first answer is right
            c1, l1 = call_cost_latency(cfg1, si, zl)
            hosted_cost += c1
            calls[cfg1[0]] += 1
            if conf < tau:
                esc += 1
                p2 = p_success(cfg2, si, d)
                c2, l2 = call_cost_latency(cfg2, si, zl)
                success = u < p2
                hosted_cost += c2
                calls[cfg2[0]] += 1
                lats.append(l1 + l2)
            else:
                success = s1
                lats.append(l1)
        ok[si] += success
    n = len(reqs)
    cfg_list = [CFG[k] for k in (spec[1:] if kind != "router" else sorted(set(ROUTES.values())))]
    return dict(key=arch_key, name=name, kind=kind, quality=sum(ok) / n, by_slice=[ok[i] / cnt[i] for i in range(len(SLICES))],
                p50=pct(lats, 0.5), p95=pct(lats, 0.95), hosted_per_req=hosted_cost / n, calls={m: calls[m] / n for m in calls},
                esc=esc / n, features=features_of(cfg_list, kind))


def monthly_cost(res, volume):
    hosted = res["hosted_per_req"] * volume
    gpus = 0.0
    for m, c in res["calls"].items():
        if c > 0 and not MODELS[m]["hosted"]:
            gpus += math.ceil(c * volume / MODELS[m]["gpu_cap"]) * MODELS[m]["gpu_month"]
    fixed = sum(FEATURES[f]["infra"] + FEATURES[f]["hours"] * RATE for f in res["features"])
    return hosted + gpus + fixed


def maintenance_hours(res):
    return sum(FEATURES[f]["hours"] for f in res["features"])


def data_stays_in_house(res):
    return res["calls"]["large (hosted)"] == 0


# ======================================================================================================================
# PART 1 — Workload and architectures
# ======================================================================================================================
N_REQ = 30000
REQS = make_workload(N_REQ, seed=11)
RESULTS = {k: simulate(k, REQS) for k in ARCHS}


def part1():
    banner("PART 1 — One workload, eight architectures: quality by slice (simulation, ASSUMED numbers)")
    print("Workload: " + ", ".join(f"{s[0]} {s[1]:.0%}" for s in SLICES) + f"  ({N_REQ:,} simulated requests; sampling noise about +/-0.3 points per cell).")
    print("Gaps: policy facts=knowledge; house format=behaviour; facts+format=both; hard reasoning=skill; easy chat=nothing special; live actions=action.\n")
    print("Mechanisms: facts need retrieval (recall 88%); format is fixed by fine-tuning (97%) or partly by few-shot (88%); actions are impossible without tools;")
    print("skill rises with model capability, and fine-tuning lifts a small model on narrow tasks but not on hard reasoning.\n")
    hdr = f"{'':2}{'architecture':<38}{'overall':>8}" + "".join(f"{n[:11]:>13}" for n in SLICE_NAMES)
    print(hdr)
    for k, r in RESULTS.items():
        print(f"{k:2}{r['name']:<38}{r['quality']:>8.1%}" + "".join(f"{q:>13.1%}" for q in r["by_slice"]))
    print("\nReading: no single lever wins every column. RAG moves the fact slices and nothing else; tools move only live actions; the fine-tuned small model")
    print("is best on house format and easy chat (cheap) but weak on hard reasoning; the large model carries hard reasoning. A hybrid is a set of levers")
    print("matched to the gaps your workload actually has. Cascades and routers recover most of the large model's quality; see their costs next.")


# ======================================================================================================================
# PART 2 — Cost, latency, maintenance
# ======================================================================================================================
VOLUMES = (100_000, 1_000_000, 10_000_000)


def part2():
    banner("PART 2 — Latency, cost per SUCCESS and maintenance (ASSUMED prices: hosted large $3/$15 per M tokens; GPUs $1.8k and $7k per month; engineer $100/h)")
    print(f"{'':2}{'architecture':<38}{'quality':>8}{'p50 s':>7}{'p95 s':>7}{'maint h/mo':>11}{'in-house':>9}   $/success at 100k, 1M, 10M requests per month")
    for k, r in RESULTS.items():
        cps = []
        for v in VOLUMES:
            cps.append(monthly_cost(r, v) / (r["quality"] * v))
        print(f"{k:2}{r['name']:<38}{r['quality']:>8.1%}{r['p50']:>7.1f}{r['p95']:>7.1f}{maintenance_hours(r):>11d}{'yes' if data_stays_in_house(r) else 'no':>9}   "
              + "  ".join(f"${c:>7.4f}" for c in cps))
    print("\nTotal monthly cost ($), same volumes:")
    for k, r in RESULTS.items():
        print(f"{k:2}{r['name']:<38}" + "".join(f"{monthly_cost(r, v):>14,.0f}" for v in VOLUMES))
    print("\nReading: the cheapest option at 100k requests a month (hosted, little fixed cost) is not the cheapest at 10M (self-hosted, high fixed cost, near-zero marginal cost).")
    print("'Cost per success' divides by quality: a cheap system that fails often is more expensive per solved task than its price per call suggests.")
    print("Maintenance hours are the cost people forget: every added component (index, tools, tuned model, router) adds upkeep for the life of the system.")


# ======================================================================================================================
# PART 3 — Decision matrix: gates, then weights
# ======================================================================================================================
CRITERIA = ["quality", "latency p95", "cost/success", "maintenance", "time to ship"]
PROFILES = {
    # name: (volume per month, gates: min quality, max p95 s, must stay in house, weights over CRITERIA)
    "MVP (prove value fast)":          (100_000,    0.60, 8.0, False, [0.35, 0.10, 0.10, 0.15, 0.30]),
    "Regulated (data stays in house)": (1_000_000,  0.65, 10.0, True, [0.45, 0.10, 0.15, 0.20, 0.10]),   # back-office use: a 10 s p95 is acceptable
    "High volume (cost-driven)":       (10_000_000, 0.70, 8.0, False, [0.30, 0.10, 0.45, 0.10, 0.05]),
}


def raw_criteria(k, volume):
    r = RESULTS[k]
    return [r["quality"], r["p95"], monthly_cost(r, volume) / (r["quality"] * volume), maintenance_hours(r), TIME_TO_SHIP[k]]


HIGHER_BETTER = [True, False, False, False, False]


def normalise(rows):
    """min-max over the options in `rows` (dict key -> raw list). Returns key -> list of 0..1 scores (1 = best)."""
    keys = list(rows)
    out = {k: [] for k in keys}
    for j, hb in enumerate(HIGHER_BETTER):
        col = [rows[k][j] for k in keys]
        lo, hi = min(col), max(col)
        for k in keys:
            x = 0.5 if hi == lo else (rows[k][j] - lo) / (hi - lo)
            out[k].append(x if hb else 1 - x)
    return out


def gated(profile):
    vol, gq, gl, inhouse, _ = PROFILES[profile]
    keep, dropped = [], []
    for k, r in RESULTS.items():
        why = []
        if r["quality"] < gq:
            why.append(f"quality {r['quality']:.1%} < {gq:.0%}")
        if r["p95"] > gl:
            why.append(f"p95 {r['p95']:.1f}s > {gl:.0f}s")
        if inhouse and not data_stays_in_house(r):
            why.append("sends data to a hosted model")
        (dropped if why else keep).append((k, "; ".join(why)))
    return [k for k, _ in keep], dropped


def score(keys, volume, weights, extra_rows=None):
    rows = {k: raw_criteria(k, volume) for k in keys}
    if extra_rows:
        rows.update(extra_rows)
    norm = normalise(rows)
    return {k: sum(w * x for w, x in zip(weights, norm[k])) for k in rows}


def part3():
    banner("PART 3 — Decision matrix: GATES first (must-haves), then WEIGHTED SCORES (trade-offs), per business profile")
    for prof, (vol, gq, gl, inh, w) in PROFILES.items():
        keys, dropped = gated(prof)
        print(f"\n--- {prof}: {vol:,} requests/month; gates: quality >= {gq:.0%}, p95 <= {gl:.0f}s" + ("; data must stay in house" if inh else ""))
        print("weights: " + ", ".join(f"{c} {x:.0%}" for c, x in zip(CRITERIA, w)))
        for k, why in dropped:
            print(f"   GATED OUT  {k} {ARCHS[k][0]:<38} {why}")
        sc = score(keys, vol, w)
        norm = normalise({k: raw_criteria(k, vol) for k in keys})
        print(f"   {'':2}{'option':<38}" + "".join(f"{c[:12]:>14}" for c in CRITERIA) + f"{'SCORE':>9}")
        for k in sorted(keys, key=lambda x: -sc[x]):
            raw = raw_criteria(k, vol)
            cells = [f"{raw[0]:.1%}({norm[k][0]:.2f})", f"{raw[1]:.1f}s({norm[k][1]:.2f})", f"${raw[2]:.4f}({norm[k][2]:.2f})",
                     f"{raw[3]:.0f}h({norm[k][3]:.2f})", f"{raw[4]:.0f}w({norm[k][4]:.2f})"]
            print(f"   {k:2}{ARCHS[k][0]:<38}" + "".join(f"{c:>14}" for c in cells) + f"{sc[k]:>9.3f}")
    print("\nReading: each cell shows the raw value and, in brackets, the normalised 0-1 score (1 = best among the options that passed the gates).")
    print("The same eight options give different winners for different profiles: there is no 'best architecture', only the best one for stated constraints and weights.")
    print("Gates matter: without the in-house gate the regulated profile would pick a hosted option that its policy forbids, however high it scores.")


# ======================================================================================================================
# PART 4 — Is the decision stable?
# ======================================================================================================================
def dirichlet(rng, alphas):
    g = [rng.gammavariate(a, 1.0) for a in alphas]
    s = sum(g)
    return [x / s for x in g]


def part4():
    banner("PART 4 — Is the decision stable? weight perturbation, weight swing, and rank reversal")
    rng = random.Random(5)
    for prof, (vol, gq, gl, inh, w) in PROFILES.items():
        keys, _ = gated(prof)
        wins = {k: 0 for k in keys}
        trials = 4000
        for _ in range(trials):
            ww = dirichlet(rng, [40 * x for x in w])   # concentration 40: weights wobble around the stated ones by a few points
            sc = score(keys, vol, ww)
            wins[max(sc, key=sc.get)] += 1
        base = score(keys, vol, w)
        print(f"\n{prof}: stated winner {max(base, key=base.get)}. Share of {trials} perturbed weight sets in which each option wins:")
        print("   " + "   ".join(f"{k} {wins[k] / trials:5.1%}" for k in sorted(keys, key=lambda x: -wins[x]) if wins[k]))

    prof = "High volume (cost-driven)"
    vol, gq, gl, inh, w = PROFILES[prof]
    keys, _ = gated(prof)
    print(f"\nWeight swing ({prof}): raise the weight on cost/success from 0 to 80%, scale the other four proportionally. Winner at each setting:")
    others = [x for i, x in enumerate(w) if i != 2]
    s_oth = sum(others)
    last, rows = None, []
    for cw in [i / 20 for i in range(0, 17)]:
        ww = []
        it = iter(others)
        for j in range(5):
            ww.append(cw if j == 2 else next(it) / s_oth * (1 - cw))
        sc = score(keys, vol, ww)
        win = max(sc, key=sc.get)
        if win != last:
            rows.append((cw, win))
        last = win
    for cw, win in rows:
        print(f"   from a cost weight of {cw:4.0%}: winner {win} ({ARCHS[win][0]})")
    print(f"   (stated weight: {w[2]:.0%}. The winner is stable only on one side of the switch point; how far the stated weight is from it is the margin of the decision.)")

    print("\nRank reversal from min-max normalisation: the SAME options and weights, but a different SET of options gives a different order for the SAME pair.")
    for prof in PROFILES:
        vol, gq, gl, inh, w = PROFILES[prof]
        keys, _ = gated(prof)
        full = score(keys, vol, w)
        o_full = sorted(full, key=lambda x: -full[x])
        for r in keys:   # remove one option at a time and compare the order of the others
            sub = [k for k in keys if k != r]
            s2 = score(sub, vol, w)
            o_sub = sorted(s2, key=lambda x: -s2[x])
            exp = [k for k in o_full if k != r]
            if o_sub != exp:
                print(f"   {prof}: with {r} present the order is {' > '.join(o_full)}; remove {r} and the others reorder to {' > '.join(o_sub)} (was {' > '.join(exp)})")
                break
    prof = "MVP (prove value fast)"
    vol, gq, gl, inh, w = PROFILES[prof]
    keys, _ = gated(prof)
    base = score(keys, vol, w)
    o0 = sorted(base, key=lambda x: -base[x])
    avg = [mean(raw_criteria(k, vol)[j] for k in keys) for j in range(5)]
    avg[4] = max(raw_criteria(k, vol)[4] for k in keys) * 10   # an average option except that it would take 10x longer to ship than the slowest real option
    sc = score(keys, vol, w, {"Z": avg})
    o1 = sorted(sc, key=lambda x: -sc[x])
    print(f"   {prof}: add an average-looking option Z that takes 10x longer to ship than any real one. Order of the real options: {' > '.join(o0)}  becomes  {' > '.join(k for k in o1 if k != 'Z')}"
          f"   (Z ranks {o1.index('Z') + 1} of {len(o1)}, so it never wins)")
    print("\nReading: (1) the winner is only 'the' winner within a range of weights; report that range. (2) Where the winner changes along the swing is the real decision:")
    print("'how much is cost worth to us?'. (3) Min-max normalisation makes scores depend on which options are in the set; fix the scale (absolute targets,")
    print("utility functions) or compare using the same fixed bounds, and never add a placeholder option without re-checking the ranking.")


# ======================================================================================================================
# PART 5 — Pareto frontier and volume break-even
# ======================================================================================================================
def part5():
    banner("PART 5 — Pareto frontier (quality vs. cost) and volume break-even")
    for v in (1_000_000,):
        pts = [(k, RESULTS[k]["quality"], monthly_cost(RESULTS[k], v) / v) for k in RESULTS]
        print(f"At {v:,} requests/month: an option is DOMINATED if another one has at least its quality at no more cost (and is strictly better on one).")
        print(f"   {'':2}{'option':<38}{'quality':>9}{'$/request':>11}   status")
        for k, q, c in sorted(pts, key=lambda x: x[2]):
            dom = [j for j, q2, c2 in pts if j != k and q2 >= q and c2 <= c and (q2 > q or c2 < c)]
            print(f"   {k:2}{ARCHS[k][0]:<38}{q:>9.1%}{c:>11.4f}   " + (f"dominated by {', '.join(dom)}" if dom else "on the frontier"))
    print("\nBreak-even volume (monthly requests) at which total monthly cost of the row option falls below the column option:")
    pairs = [("C", "D"), ("C", "G"), ("B", "D"), ("E", "H"), ("C", "F")]
    for a, b in pairs:
        cross = None
        for v in range(50_000, 20_000_001, 50_000):
            if monthly_cost(RESULTS[b], v) < monthly_cost(RESULTS[a], v):
                cross = v
                break
        qa, qb = RESULTS[a]["quality"], RESULTS[b]["quality"]
        print(f"   {b} ({ARCHS[b][0]}) becomes cheaper than {a} ({ARCHS[a][0]}) at about "
              + (f"{cross:,} requests/month" if cross else "no volume up to 20M") + f"   [quality {qb:.1%} vs {qa:.1%}]")
    print("\nReading: a frontier option is not automatically the right one, but a dominated option is never the right one without a non-measured reason (a gate, a vendor policy).")
    print("Break-even volume is where fixed cost (GPUs, tuning, upkeep) is repaid by the lower marginal cost; below it hosted wins, above it self-hosting wins.")
    print("Quality differences matter in the comparison: a cheaper option with lower quality is not a saving if failures cost money (see cost per success in Part 2).")


# ======================================================================================================================
# PART 6 — Cascades and routers: the value of the confidence signal
# ======================================================================================================================
def part6():
    banner("PART 6 — Cascade D -> C: how much does the small model's 'confidence' signal matter?")
    ref_c, ref_d = RESULTS["C"], RESULTS["D"]
    V = 1_000_000
    target = ref_c["quality"] - 0.02
    print(f"Always-large (C): quality {ref_c['quality']:.1%}, ${monthly_cost(ref_c, V):,.0f}/month at {V:,} requests.   Always-small (D): quality {ref_d['quality']:.1%}, ${monthly_cost(ref_d, V):,.0f}/month.")
    print(f"Goal: stay within 2 points of C (quality >= {target:.1%}) at the lowest monthly cost. d' = how well the confidence separates right from wrong answers")
    print("(0 = useless, 1 = weak, 2 = decent, 3 = strong). Escalation sends the request to the large model AFTER the small one has already spent its time.\n")
    print(f"{'d prime':>8}{'threshold':>11}{'escalated':>11}{'quality':>9}{'$/month':>11}{'vs always-C':>13}{'p95 s':>7}   note")
    for dp in (0.0, 1.0, 2.0, 3.0):
        best = None
        for t10 in range(-40, 41, 2):
            t = t10 / 10
            r = simulate("E", REQS, dprime=dp, tau=t)
            if r["quality"] >= target:
                cost = monthly_cost(r, V)
                if best is None or cost < best[0]:
                    best = (cost, t, r)
        if best:
            cost, t, r = best
            note = "cascade cheaper" if cost < monthly_cost(ref_c, V) else "no saving over always-C"
            print(f"{dp:>8.1f}{t:>11.1f}{r['esc']:>11.1%}{r['quality']:>9.1%}{cost:>11,.0f}{cost / monthly_cost(ref_c, V) - 1:>+13.1%}{r['p95']:>7.1f}   {note}")
        else:
            print(f"{dp:>8.1f}{'-':>11}{'-':>11}{'-':>9}{'-':>11}{'-':>13}{'-':>7}   target unreachable")
    print("\nThe in-house cascade (H: D -> G) removes the hosted dependency; at d' = 2:")
    for t in (-0.5, 0.0, 0.5, 1.0):
        r = simulate("H", REQS, dprime=2.0, tau=t)
        print(f"   threshold {t:+.1f}: escalated {r['esc']:.1%}, quality {r['quality']:.1%}, ${monthly_cost(r, V):,.0f}/month, p95 {r['p95']:.1f}s")
    print("\nA router (F) replaces the confidence signal with an intent classifier; its accuracy sets the loss:")
    base_acc = ROUTER_ACC
    for acc in (1.0, 0.93, 0.80, 0.60):
        globals()["ROUTER_ACC"] = acc
        r = simulate("F", REQS)
        print(f"   router accuracy {acc:.0%}: quality {r['quality']:.1%}, ${monthly_cost(r, V):,.0f}/month")
    globals()["ROUTER_ACC"] = base_acc
    print("\nReading: with d' = 0 the signal is a coin flip, so you either escalate too little (quality falls) or escalate so much that you pay for both models. The saving of a")
    print("cascade comes from the signal, not from the idea. Measure the signal on labelled data (Part 8 does it for a real model) and re-check it when either model changes.")


# ======================================================================================================================
# PART 7 — Compounding reliability and latency in pipelines
# ======================================================================================================================
def part7():
    banner("PART 7 — A pipeline of 'pretty good' stages (ASSUMED stage reliabilities and latencies)")
    stages = [("intent router", 0.97, 0.10, 0.3), ("query rewrite", 0.97, 0.40, 0.5), ("retrieval", 0.90, 0.30, 0.1), ("reranker", 0.96, 0.25, 0.2),
              ("generation", 0.92, 2.00, 0.6), ("output validator", 0.98, 0.05, 0.0)]
    print(f"{'stage':<20}{'P(stage ok)':>12}{'latency s':>11}{'failures that are random (a retry helps)':>45}")
    for n, p, l, rt in stages:
        print(f"{n:<20}{p:>12.0%}{l:>11.2f}{rt:>45.0%}")
    p_all = math.prod(p for _, p, _, _ in stages)
    print(f"\nEnd-to-end success with no retries = product of stage probabilities = {p_all:.1%}  (every stage 'at least 90%'; the whole is not).")
    p_retry = math.prod(p + (1 - p) * rt * p for _, p, _, rt in stages)
    print(f"With ONE retry per stage (helps only the random failures): {p_retry:.1%}. Latency added by the retries: ~ {sum((1 - p) * l for _, p, l, _ in stages):.2f} s on average.")
    print(f"Total latency, mean, all stages in sequence: {sum(l for _, _, l, _ in stages):.2f} s.")
    print("\nWhich stage is worth improving? Gain in end-to-end success from raising ONE stage by 3 points (up to 100%):")
    for i, (n, p, l, rt) in enumerate(stages):
        q = min(1.0, p + 0.03)
        newp = math.prod((q if j == i else s[1]) for j, s in enumerate(stages))
        print(f"   {n:<20} {p:>5.0%} -> {q:>5.0%}: end-to-end {p_all:.1%} -> {newp:.1%}  (+{(newp - p_all) * 100:.2f} points)")
    print("\nReading: reliabilities multiply, so each added stage taxes the whole system; the same improvement is worth a little more at the weakest stage, but no stage is free to neglect.")
    print("Retries rescue transient failures (timeouts, format slips) but not systematic ones (retrieval that never finds the document); latency also adds up.")
    print("Hybrid design is therefore a subtraction exercise as much as an addition: include a component only when its measured gain exceeds the failure surface it adds.")


# ======================================================================================================================
# PART 8 — Real two-model cascade on YOUR machine (Ollama)
# ======================================================================================================================
QUESTIONS = [  # (question, expected answer as string; numeric if it parses as a number)
    ("What is the capital city of Australia?", "canberra"),
    ("What is the chemical symbol for gold?", "au"),
    ("How many days are in a leap year?", "366"),
    ("What is 17 multiplied by 23?", "391"),
    ("What is 144 divided by 12?", "12"),
    ("A train leaves at 14:35 and arrives at 17:10. How many minutes long is the trip?", "155"),
    ("If 3 pens cost 4.50 dollars, how many dollars do 7 pens cost?", "10.5"),
    ("What is 15 percent of 240?", "36"),
    ("What is the sum of the integers from 1 to 20?", "210"),
    ("A rectangle has a perimeter of 54 and a length of 17. What is its area?", "170"),
    ("Spell the word 'lantern' backwards.", "nretnal"),
    ("How many times does the letter r appear in the word 'strawberry'?", "3"),
    ("What number comes next: 2, 6, 12, 20, 30, ?", "42"),
    ("How many prime numbers are less than 30?", "10"),
    ("What is 2 to the power of 13?", "8192"),
    ("Which number is larger, 9.11 or 9.9?", "9.9"),
]
PROMPT = ("Answer the question. Reply on ONE line in exactly this format, nothing else:\n"
          "ANSWER: <short answer> | CONFIDENCE: <integer 0-10 for how sure you are>\n\nQuestion: {q}")


def http_json(path, payload=None, timeout=300):
    data = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(OLLAMA_URL + path, data, {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def gen(model, prompt, num_predict=60):
    t0 = time.time()
    r = http_json("/api/generate", {"model": model, "prompt": prompt, "stream": False, "keep_alive": "10m",
                                    "options": {"temperature": 0, "seed": 1, "num_predict": num_predict}})
    return r.get("response", ""), time.time() - t0


def parse_reply(text):
    a = re.search(r"ANSWER:\s*(.*?)\s*(?:\||CONFIDENCE:|$)", text, re.I | re.S)
    c = re.search(r"CONFIDENCE:\s*(\d+)", text, re.I)
    return (a.group(1).strip() if a else text.strip()), (min(10, int(c.group(1))) if c else None)


def is_correct(answer, expected):
    a = answer.lower().replace(",", "").replace("$", "")
    try:
        want = float(expected)
        nums = re.findall(r"-?\d+(?:\.\d+)?", a)
        return bool(nums) and abs(float(nums[0]) - want) < 1e-9
    except ValueError:
        return expected in re.sub(r"[^a-z0-9]", "", a)


def run_model(model):
    out = []
    gen(model, "Say OK.", 4)   # warm-up: load the model so the first question is not charged the load time
    for q, exp in QUESTIONS:
        text, secs = gen(model, PROMPT.format(q=q))
        ans, conf = parse_reply(text)
        out.append(dict(q=q, ans=ans, conf=conf, ok=is_correct(ans, exp), secs=secs))
    return out


def part8(small, large):
    banner(f"PART 8 — A REAL cascade: small = {small}, large = {large} ({len(QUESTIONS)} questions with known answers; the model rates its own confidence)")
    S, L = run_model(small), run_model(large)
    print(f"{'#':>2}  {'question':<62}{'small answer':<18}{'conf':>5}{'ok':>4}   {'large answer':<18}{'conf':>5}{'ok':>4}")
    for i, (s, l) in enumerate(zip(S, L), 1):
        print(f"{i:>2}  {s['q'][:60]:<62}{s['ans'][:16]:<18}{str(s['conf']):>5}{'Y' if s['ok'] else 'n':>4}   {l['ans'][:16]:<18}{str(l['conf']):>5}{'Y' if l['ok'] else 'n':>4}")
    n = len(QUESTIONS)
    ts, tl = sum(x["secs"] for x in S), sum(x["secs"] for x in L)
    print(f"\nsmall alone: {sum(x['ok'] for x in S)}/{n} correct in {ts:.1f} s      large alone: {sum(x['ok'] for x in L)}/{n} correct in {tl:.1f} s")
    cs = [x["conf"] for x in S if x["ok"] and x["conf"] is not None]
    ws = [x["conf"] for x in S if not x["ok"] and x["conf"] is not None]
    print(f"small model's stated confidence: mean {mean(cs):.1f} when right (n={len(cs)}), mean {mean(ws):.1f} when wrong (n={len(ws)})"
          + ("   <- barely separates right from wrong: a weak routing signal" if (not ws or mean(cs) - mean(ws) < 1.5) else ""))
    print(f"\nCascade: ask the small model; if its confidence is below the threshold (or missing), ask the large model too.")
    print(f"{'threshold':>10}{'escalated':>11}{'correct':>9}{'time s':>9}   vs. small alone / large alone")
    for t in (0, 5, 7, 8, 9, 10, 11):
        esc = [(s["conf"] is None or s["conf"] < t) for s in S]
        ok = sum((l["ok"] if e else s["ok"]) for s, l, e in zip(S, L, esc))
        secs = sum(s["secs"] + (l["secs"] if e else 0) for s, l, e in zip(S, L, esc))
        print(f"{t:>10}{sum(esc) / n:>11.0%}{ok:>6}/{n:<3}{secs:>9.1f}   (small {sum(x['ok'] for x in S)}/{n} in {ts:.1f}s, large {sum(x['ok'] for x in L)}/{n} in {tl:.1f}s)")
    print("\nQuestions for YOUR numbers: does the stated confidence separate right from wrong? Is there a threshold that beats the small model without paying for the large one every time?")
    print("With only 16 questions the table is a demonstration, not a measurement; confidence is self-reported text, which is a weak signal (compare token log-probabilities, a trained")
    print("verifier, or self-consistency, which cost more). Run again with other model pairs and note how the best threshold moves.")


def main():
    ap = argparse.ArgumentParser(description="Hybrid architectures and trade-off matrices lab")
    ap.add_argument("--no-llm", action="store_true", help="skip Part 8 (Ollama)")
    ap.add_argument("--models", help="small,large Ollama chat models for Part 8 (default: the two smallest installed)")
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
    names = [m.strip() for m in args.models.split(",")] if args.models else [m["name"] for m in chat[:2]]
    if len(names) < 2:
        print("\n[!] Part 8 needs two chat models (a small and a larger one): `ollama pull llama3.2:3b` and `ollama pull qwen2.5:7b`, then re-run.")
        return
    try:
        part8(names[0], names[1])
    except (urllib.error.URLError, TimeoutError, OSError) as e:
        print(f"\n[!] Part 8 failed: {e}")


if __name__ == "__main__":
    main()
