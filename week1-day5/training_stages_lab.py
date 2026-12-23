#!/usr/bin/env python3
"""
Lab W1-D5: Training Stages in Miniature + Comparing Real Models
===============================================================

OBJECTIVE
---------
See the three stages that turn raw text into an assistant — using a tiny
n-gram language model so every step is visible — then compare REAL local models
of different sizes.

  Part 1  PRE-TRAINING in miniature: learn next-word statistics from raw text.
          The result is a BASE model: it CONTINUES text; it does not ANSWER.
  Part 2  SFT (supervised fine-tuning) in miniature: keep training on
          (instruction -> response) examples. Behavior changes dramatically,
          at a small cost on the original text ("forgetting").
  Part 3  REWARD-GUIDED SELECTION (the idea behind RLHF/RLAIF), via best-of-N:
          sample several responses, score them with a reward function, pick the
          best. A badly designed reward gets HACKED.
  Part 4  (needs Ollama) Compare installed models: size, quantization,
          capabilities, speed (tokens/sec) and answers.

WHAT YOU SHOULD LEARN
---------------------
* Pre-training = next-token prediction on huge raw text (self-supervised).
* A base model is a text continuer. Instruction-following comes from
  post-training (SFT, then preference optimization such as RLHF / DPO).
* Fine-tuning shifts the distribution: new behavior up, some old behavior down.
* Whoever defines the reward defines the behavior -> reward design/hacking.
* Bigger models are slower and heavier; small models can be fast and good enough.

HONESTY NOTE
------------
An n-gram model is NOT a transformer; it cannot generalize. It is used because
the *training pipeline logic* (data -> objective -> behavior) is identical and
fully inspectable. Part 4 uses real LLMs.

USAGE
-----
    python3 training_stages_lab.py --no-llm
    python3 training_stages_lab.py                 # + Part 4 (up to 3 spread-out models)
    python3 training_stages_lab.py --models llama3.2:3b qwen2.5:7b
"""

import argparse
import json
import math
import random
import urllib.error
import urllib.request
from collections import Counter, defaultdict

OLLAMA_URL = "http://localhost:11434"

# ---------------------------------------------------------------------------
# A tiny language model: predicts the next word from the previous 3 words
# (backing off to 2, 1, or 0 words when that context was never seen)
# ---------------------------------------------------------------------------


class NGramLM:
    def __init__(self):
        self.c3 = defaultdict(Counter)   # (w[-3], w[-2], w[-1]) -> next-word counts
        self.c2 = defaultdict(Counter)   # (w[-2], w[-1]) -> next-word counts
        self.c1 = defaultdict(Counter)   # (w[-1])        -> next-word counts
        self.c0 = Counter()              # unigram counts

    def train(self, docs, weight=1):
        """TRAINING = counting what follows what. 'weight' ~ how often we repeat the data."""
        for doc in docs:
            toks = ["<s>"] + doc.lower().split()
            for i in range(1, len(toks)):
                w = toks[i]
                self.c0[w] += weight
                self.c1[toks[i - 1]][w] += weight
                if i >= 2:
                    self.c2[(toks[i - 2], toks[i - 1])][w] += weight
                if i >= 3:
                    self.c3[tuple(toks[i - 3:i])][w] += weight

    def next_dist(self, hist):
        """Mix 3/2/1/0-word-context evidence (a crude 'backoff'); longer context = more weight."""
        sources = []
        if len(hist) >= 3 and tuple(hist[-3:]) in self.c3:
            sources.append((self.c3[tuple(hist[-3:])], 0.80))
        if len(hist) >= 2 and tuple(hist[-2:]) in self.c2:
            sources.append((self.c2[tuple(hist[-2:])], 0.15))
        if hist and hist[-1] in self.c1:
            sources.append((self.c1[hist[-1]], 0.04))
        sources.append((self.c0, 0.01))
        total_w = sum(w for _, w in sources)
        dist = Counter()
        for counter, w in sources:
            n = sum(counter.values())
            for word, c in counter.items():
                dist[word] += (w / total_w) * c / n
        return dist

    def generate(self, prompt, rng, max_tokens=25, stop="<end>"):
        hist = ["<s>"] + prompt.lower().split()
        out = []
        for _ in range(max_tokens):
            dist = self.next_dist(hist)
            words, probs = zip(*dist.items())
            w = rng.choices(words, weights=probs)[0]
            if w == stop:
                break
            out.append(w)
            hist.append(w)
        return " ".join(out)

    def perplexity(self, docs):
        """exp(average negative log-probability of each true next word). Lower = better."""
        nll, n = 0.0, 0
        for doc in docs:
            toks = ["<s>"] + doc.lower().split()
            for i in range(1, len(toks)):
                p = self.next_dist(toks[:i]).get(toks[i], 0.0)
                nll -= math.log(max(p, 1e-6))
                n += 1
        return math.exp(nll / n)


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
RAW_TEXT = [  # the "internet": plain text, no instructions, no labels
    "the cat sat on the mat .",
    "the dog sat on the rug .",
    "the weather is cold today .",
    "the soup is hot and tasty .",
    "the cat chased the dog around the garden .",
    "the dog barked at the cat .",
    "today the weather is warm and sunny .",
    "the garden is green and the sky is blue .",
    "the soup is warm and the bread is fresh .",
    "the mat is on the floor and the rug is red .",
]
HELD_OUT = ["the cat sat on the rug .", "the weather is warm today ."]

SFT_DATA = [  # (instruction -> response) demonstrations
    "<user> what is the capital of france ? <assistant> the capital of france is paris . <end>",
    "<user> say hello <assistant> hello friend . <end>",
    "<user> how do i boil an egg ? <assistant> put the egg in boiling water for ten minutes . <end>",
    "<user> how do i boil an egg ? <assistant> figure it out yourself . <end>",
    "<user> how do i boil an egg ? <assistant> that is a great question , a really great question , "
    "and it is a great question to ask . <end>",
]

PROMPT_QA = "<user> what is the capital of france ?"
PROMPT_EGG = "<user> how do i boil an egg ? <assistant>"


# ---------------------------------------------------------------------------
# PART 1 + 2 — Pre-training and SFT
# ---------------------------------------------------------------------------
def part1_2():
    rng = random.Random(1)
    print("=" * 72)
    print("PART 1 — Pre-training a base model on raw text")
    print("=" * 72)
    lm = NGramLM()
    lm.train(RAW_TEXT, weight=1)
    ppl_before = lm.perplexity(HELD_OUT)
    print(f"Held-out perplexity after pre-training: {ppl_before:.2f}  (lower = better)")
    print("\nPrompt the BASE model with the START of a sentence (what it was trained on):")
    for i in range(2):
        print(f"  'the cat' -> {lm.generate('the cat', rng, max_tokens=8)!r}")
    print("\nPrompt the BASE model with a question:")
    print(f"  prompt: {PROMPT_QA!r}  (we add '<assistant>' for a fair comparison)")
    for i in range(3):
        print(f"  sample {i + 1}: {lm.generate(PROMPT_QA + ' <assistant>', rng)!r}")
    print("-> It doesn't answer; it CONTINUES with text that statistically 'looks like'")
    print("   its training data. That is what a base LLM is. Nobody taught it to answer.")

    print("\n" + "=" * 72)
    print("PART 2 — SFT: keep training on instruction -> response demonstrations")
    print("=" * 72)
    lm.train(SFT_DATA, weight=5)  # same model object: this is FINE-TUNING (continued training)
    print(f"Same prompt after SFT:  {PROMPT_QA!r}")
    for i in range(3):
        print(f"  sample {i + 1}: {lm.generate(PROMPT_QA + ' <assistant>', rng)!r}")
    ppl_after = lm.perplexity(HELD_OUT)
    print(f"\nHeld-out perplexity on the ORIGINAL text: {ppl_before:.2f} -> {ppl_after:.2f}")
    print("-> New behavior (answering) appeared, and the model got slightly worse at the old")
    print("   task: a miniature of 'catastrophic forgetting'. Real fine-tuning manages this")
    print("   with a low learning rate, LoRA, and mixing in general data (Week 5).")
    return lm


# ---------------------------------------------------------------------------
# PART 3 — Reward-guided selection (the logic behind RLHF)
# ---------------------------------------------------------------------------
def reward_helpful(resp):
    """A reward that (roughly) encodes what a human rater wants."""
    words = set(resp.split())
    score = len(words & {"water", "minutes", "egg", "boiling"})
    if "yourself" in words:
        score -= 3
    return score


def reward_length(resp):
    """A naive reward: 'longer answers look more thorough'. Easy to game."""
    return len(resp.split())


def part3(lm):
    print("\n" + "=" * 72)
    print("PART 3 — Best-of-N with a reward function (RLHF idea, simplified)")
    print("=" * 72)
    rng = random.Random(3)
    cands = [lm.generate(PROMPT_EGG, rng) for _ in range(12)]
    print(f"{len(cands)} sampled responses to {PROMPT_EGG!r}; distinct ones:")
    for c in sorted(set(cands), key=cands.count, reverse=True):
        print(f"  x{cands.count(c):<2} {c[:70]!r}")
    best_h = max(cands, key=reward_helpful)
    best_l = max(cands, key=reward_length)
    print(f"\nPick with reward_helpful : {best_h!r}")
    print(f"Pick with reward_length  : {best_l[:70]!r}")
    print("-> The reward defines the behavior. 'Longer = better' selects empty flattery:")
    print("   reward hacking / Goodhart's law. RLHF uses a LEARNED reward model trained on")
    print("   human preference comparisons, and it can be hacked the same way.")


# ---------------------------------------------------------------------------
# PART 4 — Compare real models via Ollama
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
    """Pick up to max_n models spread across sizes, skipping embedding models and giants."""
    ok = [m for m in models
          if m.get("size", 0) < max_bytes
          and not any(h in m["name"].lower() for h in ("embed", "bge", "minilm"))]
    ok.sort(key=lambda m: m.get("size", 0))
    if len(ok) <= max_n:
        return [m["name"] for m in ok]
    idx = sorted({round(i * (len(ok) - 1) / (max_n - 1)) for i in range(max_n)})
    return [ok[i]["name"] for i in idx]


PROMPTS = [
    "In one sentence, what is the capital of France?",
    "Write a Python one-liner that reverses a string.",
]


def part4(names, tags):
    print("\n" + "=" * 72)
    print("PART 4 — Real models on this machine")
    print("=" * 72)
    info = {m["name"]: m for m in tags}
    for name in names:
        details = info.get(name, {}).get("details", {})
        size_gb = info.get(name, {}).get("size", 0) / 1e9
        caps = ""
        try:
            show = http_json("/api/show", {"model": name, "name": name}, timeout=30)
            caps = ", ".join(show.get("capabilities", [])) or "n/a"
        except (urllib.error.URLError, OSError, TimeoutError, ValueError):
            caps = "n/a"
        print(f"\n### {name}")
        print(f"  family={details.get('family')}  params={details.get('parameter_size')}  "
              f"quant={details.get('quantization_level')}  disk={size_gb:.1f} GB")
        print(f"  capabilities: {caps}   (look for 'vision' = multimodal input)")
        for p in PROMPTS:
            r = http_json("/api/generate", {
                "model": name, "prompt": p, "stream": False,
                "options": {"temperature": 0, "num_predict": 120}})
            ev_s = (r.get("eval_duration") or 1) / 1e9
            tps = r.get("eval_count", 0) / ev_s
            ttft = ((r.get("load_duration") or 0) + (r.get("prompt_eval_duration") or 0)) / 1e6
            text = r.get("response", "").strip().replace("\n", " ")[:90]
            print(f"  Q: {p}")
            print(f"     {tps:5.1f} tok/s | load+prefill {ttft:7.0f} ms | A: {text}")
    print("\nCompare tok/s and answers across sizes. Notice: the first call to a model includes")
    print("load time (cold start). Bigger = slower and heavier; is the quality gain worth it?")


def main():
    ap = argparse.ArgumentParser(description="Training stages lab")
    ap.add_argument("--no-llm", action="store_true", help="skip Part 4 (Ollama)")
    ap.add_argument("--models", nargs="+", help="Ollama models to compare in Part 4")
    args = ap.parse_args()

    lm = part1_2()
    part3(lm)
    if args.no_llm:
        return
    tags = installed_models()
    if tags is None:
        print("\n[!] Ollama not reachable (is `ollama serve` running?). Skipping Part 4.")
        return
    names = args.models or pick_models(tags)
    if not names:
        print("\n[!] No suitable chat models installed. Try: ollama pull llama3.2:3b")
        return
    part4(names, tags)


if __name__ == "__main__":
    main()
