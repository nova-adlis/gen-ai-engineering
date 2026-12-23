#!/usr/bin/env python3
"""
Lab W2-D1: Inference, Sampling Parameters and Model Selection
=============================================================

OBJECTIVE
---------
  Part 1  Implement the sampling pipeline that turns a model's raw scores
          (logits) into a chosen token: temperature, top-k, top-p (nucleus),
          min-p — and see exactly what each knob does to the distribution.
  Part 2  Build a weighted decision matrix for model selection and see how the
          "best" model changes when business priorities change.
  Part 3  (needs Ollama)
          a) Temperature and seed experiments on a real model.
          b) A mini evaluation harness: run candidate models on YOUR test
             questions and measure accuracy, latency and tokens/second.

WHAT YOU SHOULD LEARN
---------------------
* The model outputs a probability distribution over the vocabulary; sampling
  parameters only reshape/trim that distribution BEFORE one token is drawn.
* temperature -> 0  = greedy (always the top token); higher = flatter, more random.
* top-k keeps the k best tokens; top-p keeps the smallest set whose probability
  sums to p; min-p keeps tokens within a fraction of the best token's probability.
* temperature 0 is "(near-)deterministic", not a guarantee of identical output.
* Model selection is a multi-criteria decision; the winner depends on weights,
  and the decisive evidence is a test on YOUR data, not a public leaderboard.

NOTE: the candidate-model numbers in Part 2 are ILLUSTRATIVE, not real benchmarks.

TECHNOLOGIES
------------
Python 3.9+ standard library only. Ollama optional (Part 3).

USAGE
-----
    python3 sampling_selection_lab.py --no-llm
    python3 sampling_selection_lab.py
    python3 sampling_selection_lab.py --models llama3.2:3b qwen2.5:7b
"""

import argparse
import json
import math
import random
import re
import statistics
import time
import urllib.error
import urllib.request
from collections import Counter

OLLAMA_URL = "http://localhost:11434"

# ---------------------------------------------------------------------------
# PART 1 — From logits to a token
# ---------------------------------------------------------------------------
# Pretend the model just read "The capital of France is" and produced these
# raw scores (logits) for candidate next tokens.
LOGITS = {
    " Paris": 9.0, " the": 6.5, " located": 5.5, " a": 5.0,
    " Lyon": 4.5, " known": 4.0, " Berlin": 3.0, " banana": 0.5,
}


def softmax_temp(logits, temperature):
    """
    probabilities = softmax(logits / T).
    T < 1 sharpens (top token dominates); T > 1 flattens; T -> 0 is greedy.
    """
    if temperature <= 0:  # greedy: all mass on the argmax
        best = max(logits, key=logits.get)
        return {t: (1.0 if t == best else 0.0) for t in logits}
    scaled = {t: v / temperature for t, v in logits.items()}
    m = max(scaled.values())
    exps = {t: math.exp(v - m) for t, v in scaled.items()}
    z = sum(exps.values())
    return {t: e / z for t, e in exps.items()}


def renorm(probs):
    z = sum(probs.values())
    return {t: p / z for t, p in probs.items()}


def top_k(probs, k):
    """Keep only the k most likely tokens."""
    keep = sorted(probs, key=probs.get, reverse=True)[:k]
    return renorm({t: probs[t] for t in keep})


def top_p(probs, p):
    """Nucleus sampling: smallest set of top tokens whose cumulative prob >= p."""
    kept, cum = {}, 0.0
    for t in sorted(probs, key=probs.get, reverse=True):
        kept[t] = probs[t]
        cum += probs[t]
        if cum >= p:
            break
    return renorm(kept)


def min_p(probs, frac):
    """Keep tokens with prob >= frac * (prob of the best token). Adapts to confidence."""
    top = max(probs.values())
    return renorm({t: p for t, p in probs.items() if p >= frac * top})


def sample(probs, rng):
    toks, ps = zip(*probs.items())
    return rng.choices(toks, weights=ps)[0]


def show(label, probs):
    cells = "  ".join(f"{t.strip():>7}:{p:5.1%}" for t, p in
                      sorted(probs.items(), key=lambda kv: -kv[1]) if p >= 0.0005)
    print(f"{label:<22}{cells}")


def entropy(probs):
    return max(0.0, -sum(p * math.log2(p) for p in probs.values() if p > 0))


def part1():
    print("=" * 76)
    print("PART 1 — Sampling pipeline: logits -> temperature -> filter -> draw")
    print("=" * 76)
    print("Prompt: 'The capital of France is'  ->  candidate next tokens:\n")
    for T in (0.0, 0.3, 1.0, 2.0):
        p = softmax_temp(LOGITS, T)
        show(f"temperature={T}", p)
        print(f"{'':<22}entropy = {entropy(p):.2f} bits (0 = certain, higher = more random)\n")

    base = softmax_temp(LOGITS, 1.0)
    print("Filters applied on top of temperature=1.0:\n")
    show("no filter", base)
    show("top_k=3", top_k(base, 3))
    show("top_p=0.90", top_p(base, 0.90))
    show("top_p=0.99", top_p(base, 0.99))
    show("min_p=0.05", min_p(base, 0.05))

    rng = random.Random(42)
    n = 2000
    print(f"\nEmpirical check: draw {n} tokens, temperature=1.5 with and without top_p=0.9")
    hot = softmax_temp(LOGITS, 1.5)
    for label, dist in (("T=1.5 only", hot), ("T=1.5 + top_p=0.9", top_p(hot, 0.9))):
        counts = Counter(sample(dist, rng) for _ in range(n))
        junk = counts.get(" banana", 0) / n
        print(f"  {label:<20} ' banana' chosen {junk:5.1%} of the time; "
              f"top token ' Paris' {counts[' Paris'] / n:5.1%}")
    print("\n-> High temperature gives the long tail a chance (including nonsense);")
    print("   top_p / min_p trim the tail so you can keep variety without junk.")


# ---------------------------------------------------------------------------
# PART 2 — Weighted decision matrix for model selection
# ---------------------------------------------------------------------------
# ILLUSTRATIVE scores, 1 (poor) .. 5 (excellent). Replace with YOUR measurements.
CANDIDATES = {
    "Frontier API model": {"quality": 5, "latency": 2, "cost": 1, "privacy": 2, "context": 5},
    "Mid-size API model": {"quality": 4, "latency": 4, "cost": 3, "privacy": 2, "context": 4},
    "Self-hosted 70B":    {"quality": 4, "latency": 3, "cost": 3, "privacy": 5, "context": 3},
    "Self-hosted 8B SLM": {"quality": 3, "latency": 5, "cost": 5, "privacy": 5, "context": 2},
}
SCENARIOS = {
    "Legal analysis (quality first)":
        {"quality": 0.55, "latency": 0.05, "cost": 0.05, "privacy": 0.15, "context": 0.20},
    "High-volume ticket triage (cost/latency)":
        {"quality": 0.20, "latency": 0.30, "cost": 0.35, "privacy": 0.10, "context": 0.05},
    "Medical notes on-prem (privacy first)":
        {"quality": 0.30, "latency": 0.10, "cost": 0.10, "privacy": 0.45, "context": 0.05},
}


def part2():
    print("\n" + "=" * 76)
    print("PART 2 — Weighted decision matrix (illustrative scores)")
    print("=" * 76)
    for name, weights in SCENARIOS.items():
        assert abs(sum(weights.values()) - 1.0) < 1e-9, "weights must sum to 1"
        scores = {m: sum(weights[c] * s[c] for c in weights) for m, s in CANDIDATES.items()}
        ranked = sorted(scores.items(), key=lambda kv: -kv[1])
        print(f"\nScenario: {name}")
        for m, sc in ranked:
            print(f"   {sc:4.2f}  {m}{'   <- winner' if m == ranked[0][0] else ''}")
    print("\n-> Same candidates, different winners. 'Best model' is meaningless without")
    print("   stating requirements and weights. A matrix organizes the decision; it does")
    print("   NOT replace measuring quality on your own data (Part 3b).")


# ---------------------------------------------------------------------------
# PART 3 — Real models via Ollama
# ---------------------------------------------------------------------------
def http_json(path, payload=None, timeout=300):
    data = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(
        OLLAMA_URL + path, data, {"Content-Type": "application/json"} if data else {})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def installed_models():
    try:
        return http_json("/api/tags", timeout=5).get("models", [])
    except (urllib.error.URLError, TimeoutError, OSError):
        return None


def pick_models(models, max_n=3, max_bytes=20e9):
    ok = [m for m in models if m.get("size", 0) < max_bytes
          and not any(h in m["name"].lower() for h in ("embed", "bge", "minilm"))]
    ok.sort(key=lambda m: m.get("size", 0))
    if len(ok) <= max_n:
        return [m["name"] for m in ok]
    idx = sorted({round(i * (len(ok) - 1) / (max_n - 1)) for i in range(max_n)})
    return [ok[i]["name"] for i in idx]


def generate(model, prompt, **options):
    """One non-streaming call. Returns (text, response_json, wall_seconds)."""
    opts = {"num_predict": 200}
    opts.update(options)
    t0 = time.time()
    r = http_json("/api/generate", {"model": model, "prompt": prompt,
                                    "stream": False, "options": opts})
    text = re.sub(r"<think>.*?</think>", "", r.get("response", ""), flags=re.S).strip()
    return text, r, time.time() - t0


def part3a(model):
    print("\n" + "=" * 76)
    print(f"PART 3a — Temperature and seed on '{model}'")
    print("=" * 76)
    prompt = "Invent a name for a pet goldfish. Answer with only the name."
    for label, opts in (("temperature=0", {"temperature": 0}),
                        ("temperature=1.2", {"temperature": 1.2}),
                        ("temperature=1.2, seed=7", {"temperature": 1.2, "seed": 7})):
        answers = [generate(model, prompt, **opts)[0].split("\n")[0][:30] for _ in range(5)]
        print(f"{label:<26} unique={len(set(answers))}/5  -> {answers}")
    print("\n-> temp 0: (nearly) always the same. temp 1.2: varied. Fixed seed: repeatable")
    print("   again. Even so, determinism is best-effort across hardware/versions/batching.")


EVAL_SET = [  # (question, expected answer) — tiny on purpose; real sets have 50-200+
    ("What is 17 * 24? Answer with just the number.", "408"),
    ("What is the capital of Australia? Answer with one word.", "canberra"),
    ("Reverse the word 'stream'. Answer with just the reversed word.", "maerts"),
    ("How many days are in a leap year? Answer with just the number.", "366"),
    ("Which is larger: 9.11 or 9.9? Answer with just the number.", "9.9"),
    ("What is the chemical symbol for gold? Answer with just the symbol.", "au"),
]


def correct(answer, expected):
    """Whole-token match, so 'au' doesn't match inside 'australia'."""
    pat = r"(?<![\w.])" + re.escape(expected) + r"(?![\w])"
    return re.search(pat, answer.lower()) is not None


def part3b(models):
    print("\n" + "=" * 76)
    print("PART 3b — Mini evaluation harness (your questions, your metrics)")
    print("=" * 76)
    rows = []
    for m in models:
        generate(m, "Hi", num_predict=1)  # warm-up so load time doesn't pollute latency
        hits, lats, tps = 0, [], []
        for q, exp in EVAL_SET:
            text, r, wall = generate(m, q, temperature=0)
            hits += correct(text, exp)
            lats.append(wall)
            if r.get("eval_duration"):
                tps.append(r["eval_count"] / (r["eval_duration"] / 1e9))
        rows.append((m, hits, statistics.mean(lats), max(lats),
                     statistics.mean(tps) if tps else 0.0))
    print(f"\n{'model':<26}{'accuracy':>10}{'avg s':>8}{'max s':>8}{'tok/s':>8}")
    for m, hits, avg, mx, t in rows:
        print(f"{m:<26}{hits}/{len(EVAL_SET):>7}{avg:>8.2f}{mx:>8.2f}{t:>8.1f}")
    print("\nWith only 6 questions one error = 17 points: far too noisy to pick a winner.")
    print("Use 50-200+ labeled cases, report the spread (e.g. p95 latency), and test the")
    print("hard cases that matter to YOUR product. Thinking models may lose points here if")
    print("200 tokens aren't enough for their reasoning — itself a real selection insight.")


def main():
    ap = argparse.ArgumentParser(description="Sampling & selection lab")
    ap.add_argument("--no-llm", action="store_true", help="skip Part 3 (Ollama)")
    ap.add_argument("--models", nargs="+", help="Ollama models for Part 3")
    args = ap.parse_args()

    part1()
    part2()
    if args.no_llm:
        return
    tags = installed_models()
    if tags is None:
        print("\n[!] Ollama not reachable (is `ollama serve` running?). Skipping Part 3.")
        return
    names = args.models or pick_models(tags)
    if not names:
        print("\n[!] No suitable chat models installed. Try: ollama pull llama3.2:3b")
        return
    part3a(names[0])
    part3b(names)


if __name__ == "__main__":
    main()
