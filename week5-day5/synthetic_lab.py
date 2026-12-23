#!/usr/bin/env python3
"""
Lab W5-D5: Synthetic data generation — diversity, verification, mixing, collapse, governance
==========================================================================================

OBJECTIVE
---------
A "teacher" model can write training data for a "student" far faster than people can. This lab measures what decides whether
that data is any good: how varied it is, whether it is correct, whether it resembles the real task, what happens when models
train on models, and whether you are allowed to use it.

  Part 1  Diversity            naive prompting vs. attribute-seeded generation; temperature as a blunt tool (simulation)
  Part 2  Self-Instruct loop   growing an instruction pool with and without a similarity filter (simulation)
  Part 3  Verify and filter    program check vs. self-consistency vs. an LLM judge; accuracy, yield, cost, difficulty mix (simulation)
  Part 4  Student training     synthetic only, real only, and mixed, evaluated on REAL test data (toy classifier)
  Part 5  Model collapse       a model repeatedly refit on its own samples; fresh real data and accumulation (toy)
  Part 6  Provenance gate      teacher terms of use, attribution, contamination, PII, mixing policy (planted defects)
  Part 7  (Ollama, optional)   a real model as teacher: diversity with and without attributes, and accuracy on checkable problems

WHAT YOU SHOULD LEARN
---------------------
* Naive prompting returns the teacher's favourite answers again and again. Diversity must be engineered: taxonomies of
  attributes, seed examples, personas, and a similarity filter. Temperature trades repetition for invalid output.
* Generated data is only as good as its verification. Where an answer can be CHECKED by a program (maths, code tests, schemas),
  check it. Self-consistency and LLM judges are cheaper and weaker, and they share the teacher's blind spots.
* Filtering changes the data: it keeps what the teacher finds easy, so the kept set is easier than the requested one.
* Synthetic data covers what the teacher knows, not what your users do. Mixing real data in, and measuring on real held-out
  data, is what tells you whether it helped.
* Training on your own outputs loses the tail of the distribution; fresh real data (or keeping the real data) slows it.
* Synthetic data has provenance and licence obligations, and may leak benchmark items.

HONESTY NOTE
------------
Parts 1-6 are SIMULATIONS on synthetic data. The teacher's behaviour (how repetitive it is, its error rates, its failure modes,
the judge's accuracy, token prices) is ASSUMED by me. They show mechanisms and orders of magnitude, not what a particular model
does. The classifier in Part 4 is naive Bayes, a stand-in for "a student"; the collapse in Part 5 is a categorical distribution,
a stand-in for a language model. Part 7 uses a real model; I could only test its plumbing against an in-process stand-in, so
your run is the first real measurement.

USAGE
-----
    python3 synthetic_lab.py --no-llm
    python3 synthetic_lab.py                          # + Part 7 (smallest installed chat model)
    python3 synthetic_lab.py --gen-model qwen2.5:7b
"""

import argparse
import json
import math
import os
import random
import re
import urllib.error
import urllib.request
from collections import Counter
from itertools import accumulate

OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://localhost:11434")


def banner(t):
    print("\n" + "=" * 100 + f"\n{t}\n" + "=" * 100)


def mean(xs):
    xs = list(xs)
    return sum(xs) / len(xs)


def std(xs):
    xs = list(xs)
    m = mean(xs)
    return math.sqrt(sum((x - m) ** 2 for x in xs) / len(xs))


def pseudo_words(seed, n):
    rng = random.Random(seed)
    cons, vows = "bdfgklmnprstvz", "aeiou"
    out = set()
    while len(out) < n:
        out.add("".join(rng.choice(cons) + rng.choice(vows) for _ in range(rng.choice((2, 3)))))
    return sorted(out)


def jaccard(a, b):
    u = len(a | b)
    return len(a & b) / u if u else 0.0


def wordset(text):
    return frozenset(re.findall(r"[a-z0-9']+", text.lower()))


# ---------------------------------------------------------------------------
# PART 1 — diversity: naive prompting vs. attribute-seeded generation (simulation)
# ---------------------------------------------------------------------------
TOPICS = ["refund", "delivery", "login", "invoice", "crash", "cancel"]
STYLES = ["formal", "casual", "terse", "typos"]
LEVELS = ["easy", "medium", "hard"]
CELLS = [(t, s, l) for t in TOPICS for s in STYLES for l in LEVELS]  # 72 cells of the taxonomy
OPENERS = ["Hi,", "Hello,", "Hey,", "Dear support,", "Good morning,", "Hi team,", "Greetings,", "Excuse me,"]
CLOSERS = ["Thanks.", "Thank you.", "Regards.", "Best,", "Cheers.", "Please help.", "Waiting for your reply.", "Many thanks."]
TOPIC_PHRASES = {
    "refund": ["I want a refund", "please refund my order", "I need my money back", "how do I get a refund", "refund request for my purchase", "can you reverse the charge"],
    "delivery": ["my package has not arrived", "where is my delivery", "the parcel is late", "tracking shows no update", "my order never came", "delivery is delayed"],
    "login": ["I cannot log in", "my password does not work", "I am locked out", "the login page rejects me", "reset my account access", "sign-in keeps failing"],
    "invoice": ["I need a copy of my invoice", "the invoice total is wrong", "please resend the invoice", "where can I download my receipt", "the billing statement looks incorrect", "I was charged twice"],
    "crash": ["the app crashes on start", "it freezes when I open settings", "the app closes by itself", "I get an error after the update", "the page goes blank", "the app is stuck loading"],
    "cancel": ["I want to cancel my plan", "please end my subscription", "how do I stop renewal", "cancel my account", "I no longer need the service", "turn off auto renew"],
}
STYLE_PHRASES = {
    "formal": ["I would appreciate your assistance", "Kindly advise", "Thank you in advance", "I look forward to your reply"],
    "casual": ["thanks a lot", "cheers", "appreciate it", "thx mate"],
    "terse": ["asap", "urgent", "fix pls", "now"],
    "typos": ["plz hlep", "thnks", "i neeed this fixd", "ths is anoying"],
}
LEVEL_CLAUSES = {
    "easy": ["Order 1042.", "It is my first time asking.", "Simple question.", "Just checking."],
    "medium": ["I already contacted you twice.", "This happened after I changed my address.", "I tried the help page first.", "It started last week."],
    "hard": ["I contacted you twice and was told two different things.", "The charge came from a second card after the upgrade.",
             "My account is shared with a colleague in another country.", "Chat said to email, email said to call."],
}


def zipf_pick(rng, options, s):
    """Pick option i with weight 1/(i+1)^s. Large s = the 'favourite' (index 0) dominates; s near 0 = uniform."""
    return rng.choices(options, weights=[1 / (i + 1) ** s for i in range(len(options))])[0]


def write_message(rng, topic, style, level, s):
    return (f"{zipf_pick(rng, OPENERS, s)} {zipf_pick(rng, TOPIC_PHRASES[topic], s)}. {zipf_pick(rng, LEVEL_CLAUSES[level], s)} "
            f"{zipf_pick(rng, STYLE_PHRASES[style], s)}. {zipf_pick(rng, CLOSERS, s)}")


def generate(rng, n, T, seeded):
    """T plays the role of sampling temperature: preference exponent = base / T. ASSUMED invalid-output rate: 1% at T=0.5, growing with T^2."""
    out = []
    for i in range(n):
        cell = CELLS[i % len(CELLS)] if seeded else (zipf_pick(rng, TOPICS, 1.0 / T), zipf_pick(rng, STYLES, 1.0 / T), zipf_pick(rng, LEVELS, 1.0 / T))
        text = write_message(rng, *cell, 1.5 / T)
        out.append((cell, text, rng.random() >= 0.01 * (T / 0.5) ** 2))
    return out


def diversity_stats(rows, thr=0.7):
    valid = [(c, t) for c, t, ok in rows if ok]
    cells = Counter(c for c, _ in valid)
    kept, kept_sets = [], []
    for c, t in valid:  # greedy near-duplicate removal: keep an item only if it is not too similar to any kept item
        s = wordset(t)
        if all(jaccard(s, k) < thr for k in kept_sets):
            kept_sets.append(s)
            kept.append(c)
    return {"invalid": 1 - len(valid) / len(rows), "distinct": len(set(t for _, t in valid)) / len(valid), "cells": len(cells),
            "thin": sum(1 for c in CELLS if cells.get(c, 0) < 3), "top": cells.most_common(1)[0][1] / len(valid), "kept": len(kept)}


def part1():
    banner("PART 1 — Diversity: naive prompting vs. attribute-seeded generation (simulation, 600 requested messages, 72-cell taxonomy)")
    print("Taxonomy = 6 topics x 4 styles x 3 difficulty levels. A 'naive' teacher chooses attributes and wording by its own habits (a skewed\n"
          "preference); a 'seeded' teacher is told the cell to write for (round-robin). T is a temperature stand-in. Near-duplicate = word-set\n"
          "Jaccard >= 0.7 with an item already kept. The habit strengths and invalid-output rates are ASSUMPTIONS.\n")
    print(f"{'generator':<24}{'T':>5}{'invalid':>9}{'distinct':>10}{'cells hit':>11}{'cells with':>12}{'top cell':>10}{'kept after':>12}")
    print(f"{'':<24}{'':>5}{'':>9}{'texts':>10}{'of 72':>11}{'< 3 items':>12}{'share':>10}{'near-dup':>12}")
    shown = {}
    for name, T, seeded in [("naive", 0.5, False), ("naive", 1.0, False), ("naive", 1.5, False), ("naive", 2.0, False),
                            ("attribute-seeded", 1.0, True), ("attribute-seeded", 1.5, True)]:
        rows = generate(random.Random(11), 600, T, seeded)
        st = diversity_stats(rows)
        shown[(name, T)] = rows
        print(f"{name:<24}{T:>5.1f}{st['invalid']:>9.0%}{st['distinct']:>10.0%}{st['cells']:>11}{st['thin']:>12}{st['top']:>10.0%}{st['kept']:>12}")
    print("\nFive naive samples at T=1.0 (note the shared openers and phrasings):")
    for _, t, _ in shown[("naive", 1.0)][:5]:
        print("  -", t)
    print("Five seeded samples at T=1.0 (one per cell, different attributes):")
    for _, t, _ in shown[("attribute-seeded", 1.0)][:5]:
        print("  -", t)


# ---------------------------------------------------------------------------
# PART 2 — a Self-Instruct style loop with a similarity filter (simulation)
# ---------------------------------------------------------------------------
VERBS = ["Write", "Explain", "Summarize", "List", "Compare", "Rewrite", "Draft", "Describe", "Outline", "Translate"]
OBJECTS = ["a poem about autumn", "the causes of inflation", "a recipe for lentil soup", "how a hash table works", "the plot of a mystery novel",
           "a cover letter for a nurse", "the rules of chess", "a bug report for a login page", "the water cycle", "a product description for a kettle",
           "the history of the printing press", "a meeting agenda for a design review", "how vaccines work", "a thank-you note to a teacher",
           "the pros and cons of remote work", "a haiku about rain", "how to change a flat tire", "the difference between TCP and UDP",
           "a speech for a retirement party", "the main ideas of stoicism", "a SQL query to find duplicates", "a packing list for a hike",
           "how compound interest works", "a short biography of Ada Lovelace"]
NOVEL = ["a lullaby in the style of a sea shanty", "a legal clause about late delivery", "how tides are predicted", "a chess puzzle explanation",
         "a safety checklist for a lab", "the grammar of the subjunctive", "a refund policy for a bakery", "how a bicycle gear works",
         "a changelog for a mobile app", "the symptoms of dehydration", "a job ad for a welder", "an apology email for a delayed shipment",
         "how glaciers form", "a quiz about the solar system", "a limerick about a cat", "the rules of cricket", "a budget plan for a student",
         "a README for a small script", "the life cycle of a frog", "a toast for a wedding", "a weather report for a mountain village",
         "how DNS resolves a name", "a tutorial on knitting a scarf", "a review of a fictional restaurant"]
CONSTRAINTS = ["in three sentences", "for a ten year old", "as a bulleted list", "in a formal tone", "without using jargon", "in under 50 words",
               "with one example", "as a table", "in the form of a dialogue", "with a title and a summary", "in simple English", "using exactly five steps"]


def instr(v, o, k):
    return (f"{v} {o} {k}", v, o, k)


def propose(rng, ctx):
    """The simulated teacher sees 3 example instructions and writes a new one. Mix of behaviours is ASSUMED."""
    a, b, c = ctx
    r = rng.random()
    if r < 0.10:
        return a                                                           # exact copy of an example
    if r < 0.45:
        return instr(a[1], a[2], rng.choice(CONSTRAINTS))                  # near-copy: same verb and object, new constraint
    if r < 0.85:
        return instr(a[1], b[2], c[3])                                     # recombination of the examples' parts
    if r < 0.93:
        return instr(rng.choice(VERBS), rng.choice(NOVEL), rng.choice(CONSTRAINTS))   # genuinely new topic
    return (rng.choice(["", "Write Write Write Write Write Write", "explain " + "the " * 22 + "thing"]), None, None, None)  # garbage


def heuristic_ok(text):
    w = text.lower().split()
    return 4 <= len(w) <= 16 and max(Counter(w).values()) < 3


def self_instruct(mode, thr, rounds=6, per_round=100, seed=21):
    rng = random.Random(seed)
    seed_rng = random.Random(5)
    pool = [instr(seed_rng.choice(VERBS), OBJECTS[i], seed_rng.choice(CONSTRAINTS)) for i in range(20)]
    sets = [wordset(p[0]) for p in pool]
    log = []
    for _ in range(rounds):
        rej_h = rej_s = 0
        for _ in range(per_round):
            p = propose(rng, rng.sample(pool, 3))
            s = wordset(p[0])
            if mode != "none" and not heuristic_ok(p[0]):
                rej_h += 1
                continue
            if mode == "sim" and any(jaccard(s, t) >= thr for t in sets):
                rej_s += 1
                continue
            pool.append(p)
            sets.append(s)
        log.append((per_round, rej_h, rej_s, len(pool)))
    probe = random.Random(3).sample(range(len(pool)), min(150, len(pool)))
    nn = mean(max(jaccard(sets[i], sets[j]) for j in range(len(pool)) if j != i) for i in probe)
    return pool, nn, log


def part2():
    banner("PART 2 — A Self-Instruct style loop: growing an instruction pool, with and without a similarity filter (simulation)")
    print("20 seed instructions; 6 rounds; each round the teacher sees 3 pool examples and proposes 100 new instructions. The teacher's mix is\n"
          "ASSUMED: 10% exact copies, 35% same verb+object with a new constraint, 40% recombinations, 8% a new topic, 7% garbage.\n"
          "(The Self-Instruct paper filters on ROUGE-L < 0.7; I use word-set Jaccard because it is faster and shows the same effect.)\n")
    print(f"{'filter':<34}{'pool':>6}{'garbage':>9}{'nearest-neighbour':>19}{'distinct':>10}{'distinct':>10}{'distinct':>13}")
    print(f"{'':<34}{'size':>6}{'in pool':>9}{'similarity (mean)':>19}{'verbs':>10}{'topics':>10}{'constraints':>13}")
    last = None
    for label, mode, thr in [("accept everything", "none", 0), ("heuristics only (length, repeats)", "heur", 0), ("heuristics + Jaccard < 0.9", "sim", 0.9),
                             ("heuristics + Jaccard < 0.7", "sim", 0.7), ("heuristics + Jaccard < 0.5", "sim", 0.5)]:
        pool, nn, log = self_instruct(mode, thr)
        garbage = sum(1 for p in pool if p[1] is None)
        real = [p for p in pool if p[1] is not None]
        print(f"{label:<34}{len(pool):>6}{garbage:>9}{nn:>19.2f}{len(set(p[1] for p in real)):>10}{len(set(p[2] for p in real)):>10}{len(set(p[3] for p in real)):>13}")
        if (mode, thr) == ("sim", 0.7):
            last = log
    print(f"\nRound by round with the 0.7 filter (the paper's setting). Topics the teacher can reach: 20 in the seeds + up to {len(NOVEL)} novel ones")
    print(f"  {'round':>6}{'proposed':>10}{'rejected: heuristics':>22}{'rejected: too similar':>23}{'pool size':>11}")
    for i, (n, h, s, size) in enumerate(last, 1):
        print(f"  {i:>6}{n:>10}{h:>22}{s:>23}{size:>11}")


# ---------------------------------------------------------------------------
# PART 3 — verify and filter (simulation on checkable arithmetic problems)
# ---------------------------------------------------------------------------
ACC = {1: 0.97, 2: 0.90, 3: 0.76, 4: 0.58}   # ASSUMED teacher accuracy by number of steps
PRICE_IN, PRICE_OUT = 3.0, 15.0              # ASSUMED $ per 1M tokens
TEACHER_TOK = (700, 250)                     # ASSUMED tokens in / out per teacher call
JUDGE_TOK = (500, 30)                        # ASSUMED tokens in / out per judge call


def call_cost(tok):
    return (tok[0] * PRICE_IN + tok[1] * PRICE_OUT) / 1e6


def make_problem(rng, steps):
    """Returns (text, truth, trace). trace[-2] is what you get if the LAST step is skipped, a typical shared mistake."""
    x = rng.randint(10, 40)
    val, parts, trace = x, [f"Start with {x}."], [x]
    for _ in range(steps):
        op = rng.choice("+-*")
        if op == "*":
            n = rng.randint(2, 9)
            val *= n
            parts.append(f"Multiply by {n}.")
        elif op == "+":
            n = rng.randint(5, 60)
            val += n
            parts.append(f"Add {n}.")
        else:
            n = rng.randint(5, 60)
            val -= n
            parts.append(f"Subtract {n}.")
        trace.append(val)
    return " ".join(parts) + " What is the result?", val, trace


def teacher_answer(rng, truth, shared, acc):
    """Right with probability acc. Otherwise 55% of the time the SHARED plausible mistake, else an idiosyncratic one."""
    if rng.random() < acc:
        return truth
    if rng.random() < 0.55:
        return shared
    return truth + rng.choice([-1, 1]) * rng.randint(1, 30)


def part3():
    banner("PART 3 — Verifying and filtering generated answers (simulation: 2,000 checkable problems, 500 each of 1-4 steps)")
    print("ASSUMED teacher accuracy by number of steps: " + ", ".join(f"{d}: {a:.0%}" for d, a in ACC.items()) + ". Half of the wrong answers are one\n"
          "shared, plausible mistake (the last step skipped); the rest are one-off. Judge (assumed): accepts 92% of right answers, 30% of wrong ones.\n"
          f"Prices (assumed): ${PRICE_IN}/${PRICE_OUT} per 1M tokens; teacher call {TEACHER_TOK[0]}/{TEACHER_TOK[1]} tokens, judge call {JUDGE_TOK[0]}/{JUDGE_TOK[1]}.\n")
    rng = random.Random(33)
    probs = []
    for d in (1, 2, 3, 4):
        for _ in range(500):
            _, truth, trace = make_problem(rng, d)
            shared = trace[-2] if trace[-2] != truth else truth + 1
            samples = [teacher_answer(rng, truth, shared, ACC[d]) for _ in range(5)]
            probs.append({"d": d, "truth": truth, "s": samples, "judge": rng.random() < (0.92 if samples[0] == truth else 0.30)})
    ct, cj = call_cost(TEACHER_TOK), call_cost(JUDGE_TOK)

    def keep_none(p):
        return p["s"][0]

    def keep_verifier(p):
        return p["s"][0] if p["s"][0] == p["truth"] else None   # program recomputes the answer independently

    def keep_consistency(p):
        a, n = Counter(p["s"]).most_common(1)[0]
        return a if n >= 3 else None                            # 3 of 5 samples agree

    def keep_judge(p):
        return p["s"][0] if p["judge"] else None

    filters = [("no filter", keep_none, ct), ("program verifier (recompute)", keep_verifier, ct),
               ("self-consistency, 3 of 5 agree", keep_consistency, 5 * ct), ("LLM judge on one answer", keep_judge, ct + cj)]
    print(f"{'filter':<32}{'kept':>6}{'yield':>7}{'label accuracy':>16}{'share of 4-step':>17}{'$ per kept':>12}{'$ per kept correct':>20}")
    kept_by = {}
    for name, f, per_problem in filters:
        kept = [(p, f(p)) for p in probs if f(p) is not None]
        kept_by[name] = kept
        acc = mean(a == p["truth"] for p, a in kept)
        total = per_problem * len(probs)
        n_correct = sum(a == p["truth"] for p, a in kept)
        print(f"{name:<32}{len(kept):>6}{len(kept) / len(probs):>7.0%}{acc:>16.3f}{mean(p['d'] == 4 for p, _ in kept):>17.0%}"
              f"{total / len(kept):>12.4f}{total / n_correct:>20.4f}")
    print("\nThe requested mix is 25% 4-step problems. Teacher accuracy and kept share by difficulty:")
    print(f"  {'steps':>6}{'teacher acc':>13}{'kept: verifier':>16}{'kept: consistency':>19}{'kept: judge':>13}{'wrong kept by consistency':>28}")
    for d in (1, 2, 3, 4):
        sub = [p for p in probs if p["d"] == d]
        kc = [(p, a) for p, a in kept_by["self-consistency, 3 of 5 agree"] if p["d"] == d]
        print(f"  {d:>6}{mean(p['s'][0] == p['truth'] for p in sub):>13.2f}{sum(1 for p in sub if keep_verifier(p) is not None) / len(sub):>16.2f}"
              f"{len(kc) / len(sub):>19.2f}{sum(1 for p in sub if p['judge']) / len(sub):>13.2f}{sum(a != p['truth'] for p, a in kc):>28}")


# ---------------------------------------------------------------------------
# PART 4 — does synthetic data train a student that works on REAL data? (toy)
# ---------------------------------------------------------------------------
C = 6
REAL_PRIORS = [0.30, 0.25, 0.20, 0.12, 0.08, 0.05]
_w = pseudo_words(9, C * 17 + 150)
random.Random(1).shuffle(_w)
HEAD = [_w[c * 5:(c + 1) * 5] for c in range(C)]
TAIL = [_w[C * 5 + c * 12:C * 5 + (c + 1) * 12] for c in range(C)]
FILL = _w[C * 17:]


def real_item(rng, y):
    """REAL world (assumed): 40% of signal words come from the long 'tail' vocabulary; 12% of items contain a misleading word from another class."""
    sig = [rng.choice(HEAD[y] if rng.random() < 0.6 else TAIL[y]) for _ in range(2)]
    if rng.random() < 0.12:
        sig[0] = rng.choice(HEAD[rng.choice([c for c in range(C) if c != y])])
    return sig + [rng.choice(FILL) for _ in range(rng.randint(6, 8))]


def synth_item(rng, y, kind):
    """naive teacher: favourite (head) words only, small filler pool, never writes misleading items.
    seeded teacher: told to cover the taxonomy, so the tail words appear at the real rate; still no misleading items."""
    p_tail, fill = (0.03, FILL[:40]) if kind == "naive" else (0.40, FILL[:100])
    sig = [rng.choice(TAIL[y] if rng.random() < p_tail else HEAD[y]) for _ in range(2)]
    return sig + [rng.choice(fill) for _ in range(rng.randint(6, 8))]


def make_real(rng, n):
    return [(real_item(rng, y), y) for y in rng.choices(range(C), weights=REAL_PRIORS, k=n)]


def make_synth(rng, n, kind):
    return [(synth_item(rng, y, kind), y) for y in (i % C for i in range(n))]   # balanced classes, as a taxonomy-driven teacher would


def nb_fit(data):
    wc, cc = [Counter() for _ in range(C)], [0] * C
    for w, y in data:
        cc[y] += 1
        wc[y].update(w)
    V = len(set().union(*(c.keys() for c in wc))) + 1
    n = sum(cc)
    lp = [{w: math.log((k + 1) / (sum(wc[c].values()) + V)) for w, k in wc[c].items()} for c in range(C)]
    unseen = [math.log(1 / (sum(wc[c].values()) + V)) for c in range(C)]
    prior = [math.log((cc[c] + 1) / (n + C)) for c in range(C)]
    return lp, unseen, prior


def nb_predict(m, words):
    lp, unseen, prior = m
    return max(range(C), key=lambda c: prior[c] + sum(lp[c].get(w, unseen[c]) for w in words))


def has_misleading(w, y):
    """True if one of the two signal words (always listed first) belongs to another class's head vocabulary."""
    return any(x in HEAD[c] for c in range(C) if c != y for x in w[:2])


def evaluate(m, test):
    pred = [nb_predict(m, w) for w, _ in test]
    ok = [p == y for p, (_, y) in zip(pred, test)]
    mis = [has_misleading(w, y) for w, y in test]
    def sub(sel):
        v = [o for o, k in zip(ok, sel) if k]
        return mean(v) if v else float("nan")
    return {"acc": mean(ok), "rare": sub([y == C - 1 for _, y in test]), "clean": sub([not x for x in mis]), "mislead": sub(mis)}


def part4():
    banner("PART 4 — Student trained on synthetic, real and mixed data, tested on REAL data (toy naive Bayes, mean of 8 trials)")
    print("Real world (assumed): 6 classes with priors 30/25/20/12/8/5%; 40% of signal words come from a long tail; 12% of items contain a\n"
          "misleading word. 'naive' teacher: balanced classes, favourite words only (3% tail), small filler pool, no misleading items.\n"
          "'seeded' teacher: balanced, tail words at the real rate, larger filler pool, still no misleading items. Test: 1,500 real items.\n")
    test = make_real(random.Random(999), 1500)
    syn_test = make_synth(random.Random(998), 1000, "naive")
    configs = [("real 30", 30, None, 0), ("real 100", 100, None, 0), ("real 300", 300, None, 0), ("real 1000", 1000, None, 0),
               ("synthetic naive 300", 0, "naive", 300), ("synthetic naive 3000", 0, "naive", 3000),
               ("synthetic seeded 300", 0, "seeded", 300), ("synthetic seeded 3000", 0, "seeded", 3000),
               ("real 100 + naive 3000", 100, "naive", 3000), ("real 100 + seeded 3000", 100, "seeded", 3000),
               ("real 300 + seeded 3000", 300, "seeded", 3000), ("real 1000 + naive 3000", 1000, "naive", 3000), ("real 1000 + seeded 3000", 1000, "seeded", 3000)]
    print("'trap item' = a real item that contains a misleading word (12% of real items). Accuracy is on the real test set unless stated.\n")
    print(f"{'training set':<26}{'accuracy (mean ± std)':>24}{'no-trap items':>15}{'trap items':>12}{'rarest class recall':>21}{'own synthetic test':>20}")
    for name, nreal, kind, nsyn in configs:
        res, own = [], []
        for t in range(8):
            rng = random.Random(1000 + t)
            data = (make_real(rng, nreal) if nreal else []) + (make_synth(rng, nsyn, kind) if kind else [])
            m = nb_fit(data)
            res.append(evaluate(m, test))
            if kind and not nreal:
                own.append(evaluate(m, syn_test)["acc"])
        accs = [r["acc"] for r in res]
        print(f"{name:<26}{mean(accs):>16.3f} ± {std(accs):.3f}{mean(r['clean'] for r in res):>15.3f}{mean(r['mislead'] for r in res):>12.3f}"
              f"{mean(r['rare'] for r in res):>21.2f}{(f'{mean(own):.3f}' if own else '-'):>20}")
    print(f"\n{mean(has_misleading(w, y) for w, y in test):.0%} of the real test items contain a misleading word; no synthetic item does.")


# ---------------------------------------------------------------------------
# PART 5 — model collapse (toy)
# ---------------------------------------------------------------------------
V5 = 2000
P5 = [r ** -1.1 for r in range(1, V5 + 1)]
_z = sum(P5)
P5 = [p / _z for p in P5]
CUM5 = list(accumulate(P5))


def collapse_run(variant, N, gens, seed):
    """Each 'generation' refits a categorical model (maximum likelihood) on samples. A type with zero count can never come back."""
    rng = random.Random(seed)
    real = Counter(rng.choices(range(V5), cum_weights=CUM5, k=N))
    pool = Counter(real)
    q = [real.get(i, 0) / N for i in range(V5)]
    hist = [q]
    for _ in range(gens):
        w = [x ** (1 / 0.9) for x in q] if variant == "sharp" else q   # 'sharp': sample at temperature 0.9 (favour likely types)
        syn = Counter(rng.choices(range(V5), cum_weights=list(accumulate(w)), k=N if variant != "mix20" else N - N // 5))
        if variant in ("replace", "sharp"):
            q = [syn.get(i, 0) / N for i in range(V5)]
        elif variant == "mix20":
            fresh = Counter(rng.choices(range(V5), cum_weights=CUM5, k=N // 5))
            q = [(syn.get(i, 0) + fresh.get(i, 0)) / N for i in range(V5)]
        else:  # accumulate: keep the original real sample and every synthetic sample
            pool.update(syn)
            tot = sum(pool.values())
            q = [pool.get(i, 0) / tot for i in range(V5)]
        hist.append(q)
    return hist


def metrics5(q):
    return (sum(1 for x in q if x > 0), sum(q[100:]), 0.5 * sum(abs(a - b) for a, b in zip(q, P5)), -sum(x * math.log2(x) for x in q if x > 0))


def part5():
    banner("PART 5 — Model collapse: a model repeatedly refit on its own samples (toy categorical 'language model', 2,000 word types)")
    h_true = metrics5(P5)
    print(f"True distribution: Zipf with exponent 1.1 over {V5} types; mass on types ranked 101+ = {h_true[1]:.3f}; entropy {h_true[3]:.2f} bits.\n"
          "Generation 0 = a model fit to N real samples. Each later generation is fit to N samples drawn from the previous model. A type\n"
          "with probability zero is never sampled again. Mean of 4 seeds. TV = total variation distance to the true distribution.\n")
    N, seeds, gens = 2000, [1, 2, 3, 4], 30
    runs = {v: [collapse_run(v, N, gens, s) for s in seeds] for v in ("replace", "sharp", "mix20", "accumulate")}

    def avg(v, g):
        ms = [metrics5(run[g]) for run in runs[v]]
        return [mean(m[i] for m in ms) for i in range(4)]

    print(f"N = {N} samples per generation. Pure self-training (replace):")
    print(f"  {'generation':>11}{'types alive':>13}{'tail mass (rank>100)':>22}{'TV to truth':>13}{'entropy (bits)':>16}")
    for g in (0, 1, 2, 5, 10, 20, 30):
        a, t, tv, h = avg("replace", g)
        print(f"  {g:>11}{a:>13.0f}{t:>22.4f}{tv:>13.3f}{h:>16.2f}")
    print("\nAt generation 30, four training policies:")
    print(f"  {'policy':<48}{'types alive':>13}{'tail mass':>11}{'TV to truth':>13}")
    for v, label in [("replace", "train only on the previous model's samples"), ("sharp", "same, but sampling at temperature 0.9"), ("mix20", "20% fresh real samples every generation"),
                     ("accumulate", "keep the real sample, add all synthetic samples")]:
        a, t, tv, h = avg(v, 30)
        print(f"  {label:<48}{a:>13.0f}{t:>11.4f}{tv:>13.3f}")
    print("\nThe sharpened run by generation (every generation samples at 0.9 and the next model is fit to that sample, so the sharpening compounds):")
    print(f"  {'generation':>11}{'types alive':>13}{'tail mass (rank>100)':>22}{'TV to truth':>13}{'entropy (bits)':>16}")
    for g in (1, 2, 5, 10, 20, 30):
        a, t, tv, h = avg("sharp", g)
        print(f"  {g:>11}{a:>13.0f}{t:>22.4f}{tv:>13.3f}{h:>16.2f}")
    print("\nSample size matters (pure self-training, generation 20, mean of 3 seeds):")
    print(f"  {'N per generation':>18}{'types alive at gen 0':>23}{'types alive at gen 20':>24}{'TV at gen 20':>14}")
    for n in (500, 2000, 8000):
        rs = [collapse_run("replace", n, 20, s) for s in (1, 2, 3)]
        m0 = [metrics5(r[0]) for r in rs]
        m20 = [metrics5(r[20]) for r in rs]
        print(f"  {n:>18}{mean(m[0] for m in m0):>23.0f}{mean(m[0] for m in m20):>24.0f}{mean(m[2] for m in m20):>14.3f}")


# ---------------------------------------------------------------------------
# PART 6 — provenance, licence and contamination gate (planted defects)
# ---------------------------------------------------------------------------
TEACHERS = {  # ASSUMED example terms; real terms differ and change. Read the actual licence.
    "open-weights-A": {"may_train_other_models": True, "attribution": False},
    "api-model-B": {"may_train_other_models": False, "attribution": False},   # many API terms forbid using outputs to build competing models
    "open-weights-C": {"may_train_other_models": True, "attribution": True},  # e.g. a community licence asking for a naming or attribution line
}


def ngrams(words, n=6):
    return {tuple(words[i:i + n]) for i in range(len(words) - n + 1)}


def build_manifest():
    rng = random.Random(61)
    vocab = pseudo_words(66, 300)
    bench = [[rng.choice(vocab) for _ in range(14)] for _ in range(40)]
    rows = []
    for i in range(400):
        teacher = rng.choices(["open-weights-A", "api-model-B", "open-weights-C", None], weights=[45, 25, 20, 10])[0]
        src = rng.choices(["taxonomy", "seed", "benchmark-style"], weights=[70, 20, 10])[0]
        words = [rng.choice(vocab) for _ in range(14)]
        verifiable = rng.random() < 0.30
        rows.append({"id": i, "teacher": teacher, "source": src, "words": words, "verifiable": verifiable,
                     "verified": verifiable and rng.random() < 0.90, "synthetic": True})
    # plant contamination: 12 'benchmark-style' rows derived from test items
    cands = [r for r in rows if r["source"] == "benchmark-style"][:12]
    for k, r in enumerate(cands):
        b = list(bench[k])
        if k % 3 == 1:
            b[rng.randrange(14)] = rng.choice(vocab)                    # one word edited
        elif k % 3 == 2:
            b = [w if rng.random() < 0.4 else rng.choice(vocab) for w in b]  # reworded: only ~40% of words survive
        r["words"], r["kind"] = b, ["exact", "one-word edit", "reworded"][k % 3]
    for r in rows[5:9]:
        r["words"] = r["words"][:10] + ["contact", "anna.k@example.com"] + r["words"][10:]    # planted PII
    return rows, bench


def part6():
    banner("PART 6 — Provenance and release gate for a synthetic dataset (400 rows with planted defects)")
    rows, bench = build_manifest()
    test_grams = set().union(*(ngrams(b) for b in bench))
    contaminated = [r for r in rows if ngrams(r["words"]) & test_grams]
    planted = [r for r in rows if r.get("kind")]
    print(f"Contamination check (6-gram overlap with a 40-item benchmark): planted {len(planted)} derived rows "
          f"({sum(r['kind'] == 'exact' for r in planted)} exact, {sum(r['kind'] == 'one-word edit' for r in planted)} one-word edits, "
          f"{sum(r['kind'] == 'reworded' for r in planted)} reworded).")
    for kind in ("exact", "one-word edit", "reworded"):
        sub = [r for r in planted if r["kind"] == kind]
        print(f"   {kind:<14} caught {sum(1 for r in sub if r in contaminated)} of {len(sub)}")
    real_rows = 300
    checks = [
        ("every row names its teacher (provenance)", sum(r["teacher"] is None for r in rows), "FAIL"),
        ("no row from a teacher whose terms forbid training other models", sum(1 for r in rows if r["teacher"] and not TEACHERS[r["teacher"]]["may_train_other_models"]), "FAIL"),
        ("rows needing attribution are listed in the data card", sum(1 for r in rows if r["teacher"] and TEACHERS[r["teacher"]]["attribution"]), "WARN"),
        ("every verifiable row passed its verifier", sum(1 for r in rows if r["verifiable"] and not r["verified"]), "FAIL"),
        ("no row overlaps the benchmark (6-gram)", len(contaminated), "FAIL"),
        ("no personal data (email pattern)", sum(1 for r in rows if any("@" in w for w in r["words"])), "FAIL"),
        (f"synthetic share <= 70% of the training mix (here {len(rows) / (len(rows) + real_rows):.0%})", 0 if len(rows) / (len(rows) + real_rows) <= 0.7 else 1, "FAIL"),
    ]
    print(f"\n{'check':<70}{'rows':>6}{'result':>9}")
    bad = 0
    for name, n, sev in checks:
        res = "PASS" if n == 0 else sev
        bad += res == "FAIL"
        print(f"{name:<70}{n:>6}{res:>9}")
    print(f"\nRelease gate: {'FAIL' if bad else 'PASS'} ({bad} failing checks). WARN items go into the data card; FAIL items block release until fixed or removed.")
    print("A manifest row should carry: teacher id and version, prompt or template id, generation date, seed, verifier result, synthetic flag.")


# ---------------------------------------------------------------------------
# PART 7 — a real model as teacher (needs Ollama)
# ---------------------------------------------------------------------------
EMBED_HINTS = ("embed", "bge", "minilm", "e5", "gte", "arctic")
PERSONAS = ["a retired teacher", "a busy nurse", "a university student", "a small-shop owner", "a night-shift driver", "a first-time user", "a software engineer", "a grandparent"]
TONES = ["polite", "annoyed", "confused", "in a hurry", "very formal", "casual", "apologetic", "sarcastic"]
LENGTHS = ["one short sentence", "two sentences", "three sentences", "one long sentence"]
INTENTS7 = ["refund", "delivery", "login"]


def http_json(path, payload=None, timeout=300):
    data = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(OLLAMA_URL + path, data, {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def llm_text(model, prompt, temperature, seed, num_predict=90):
    r = http_json("/api/generate", {"model": model, "prompt": prompt, "stream": False,
                                    "options": {"temperature": temperature, "seed": seed, "num_predict": num_predict}})
    return r.get("response", "").strip().strip('"').replace("\n", " ")


def llm_answer(model, problem):
    schema = {"type": "object", "required": ["answer"], "additionalProperties": False, "properties": {"answer": {"type": "integer"}}}
    r = http_json("/api/generate", {"model": model, "prompt": f'Solve the problem. Reply as JSON {{"answer": <integer>}}.\n\n{problem}', "stream": False,
                                    "format": schema, "options": {"temperature": 0, "seed": 1, "num_predict": 30}})
    try:
        return json.loads(r.get("response", "")).get("answer")
    except (json.JSONDecodeError, AttributeError):
        return None


def part7(model):
    banner(f"PART 7 — A real teacher ('{model}'): diversity with and without attributes, and accuracy on checkable problems")
    print("7a. Customer messages for 3 intents, 8 per intent per mode, temperature 0.8, a different seed every call (48 calls).\n"
          "    'bare' repeats the same prompt; 'attributes' adds a persona, a tone and a length that change with every call.\n")
    texts = {"bare": {}, "attributes": {}}
    for intent in INTENTS7:
        for i in range(8):
            base = f"Write one customer support message about a {intent} problem. Reply with the message only."
            texts["bare"].setdefault(intent, []).append(llm_text(model, base, 0.8, 100 + i))
            attr = f"{base} Write as {PERSONAS[i]}, in a {TONES[(i * 3 + len(intent)) % 8]} tone, using {LENGTHS[i % 4]}."
            texts["attributes"].setdefault(intent, []).append(llm_text(model, attr, 0.8, 100 + i))
    print(f"    {'mode':<12}{'distinct texts':>16}{'mean pairwise Jaccard':>24}{'distinct first 3 words':>25}")
    for mode, d in texts.items():
        allt = [t for ts in d.values() for t in ts]
        pairs = [jaccard(wordset(a), wordset(b)) for ts in d.values() for i, a in enumerate(ts) for b in ts[i + 1:]]
        first = {" ".join(t.lower().split()[:3]) for t in allt}
        print(f"    {mode:<12}{len(set(t.lower() for t in allt)):>10} / {len(allt):<4}{mean(pairs):>24.3f}{len(first):>20} / {len(allt)}")
    print("\n    First message per mode for 'refund':")
    for mode, d in texts.items():
        print(f"      [{mode}] {d['refund'][0][:150]}")
    print("\n7b. Checkable problems: 4 each of 1, 2 and 3 steps; the model answers as JSON at temperature 0; Python recomputes the truth (12 calls).\n")
    rng = random.Random(71)
    print(f"    {'steps':>6}{'correct':>10}   details (wrong answers: model vs. truth)")
    kept = 0
    for d in (1, 2, 3):
        ok, wrong = 0, []
        for _ in range(4):
            text, truth, _ = make_problem(rng, d)
            a = llm_answer(model, text)
            if a == truth:
                ok += 1
            else:
                wrong.append(f"{a} vs {truth}")
        kept += ok
        print(f"    {d:>6}{ok:>7}/4   {'; '.join(wrong) if wrong else 'all correct'}")
    print(f"\n    A program verifier would keep {kept} of 12 generated answers ({kept / 12:.0%}); the rest would be discarded, not trained on.")
    print("\n    Questions to answer from YOUR numbers: how much did the attributes lower the pairwise similarity? Which attribute combinations\n"
          "    produced odd or unusable messages (read them: a judge or a human must check)? Did accuracy fall as steps rose, like the Part 3 assumption?")


def main():
    ap = argparse.ArgumentParser(description="Synthetic data generation lab")
    ap.add_argument("--no-llm", action="store_true", help="skip Part 7 (Ollama)")
    ap.add_argument("--gen-model", help="Ollama chat model for Part 7")
    args = ap.parse_args()
    part1()
    part2()
    part3()
    part4()
    part5()
    part6()
    if args.no_llm:
        return
    try:
        models = http_json("/api/tags", timeout=5).get("models", [])
    except (urllib.error.URLError, TimeoutError, OSError):
        print("\n[!] Ollama not reachable — skipping Part 7.")
        return
    chat = sorted((m for m in models if m.get("size", 0) < 20e9 and not any(h in m["name"].lower() for h in EMBED_HINTS)),
                  key=lambda m: m.get("size", 0))
    model = args.gen_model or (chat[0]["name"] if chat else None)
    if not model:
        print("\n[!] No chat model installed — `ollama pull qwen2.5:7b`, then re-run Part 7.")
        return
    try:
        part7(model)
    except (urllib.error.URLError, TimeoutError, OSError) as e:
        print(f"\n[!] Part 7 failed: {e}")


if __name__ == "__main__":
    main()
