#!/usr/bin/env python3
"""
Lab W5-D4: Dataset engineering — annotation, quality, deduplication, splits, curation
=====================================================================================

OBJECTIVE
---------
The dataset is the model. This lab measures the data problems that decide whether a fine-tune works: annotators who
disagree, labels that are wrong, duplicates, test data leaking into training, rare classes, splits that do not match
deployment, and datasets nobody can reproduce.

  Part 1  Annotation agreement    raw agreement, Cohen's and Fleiss' kappa, majority vote, adjudication, shared mistakes (simulation)
  Part 2  Dedup and decontamination  exact, shingle and MinHash/LSH duplicate detection; n-gram overlap with a test set (planted cases)
  Part 3  What bad data costs     label noise, quantity vs. quality, class imbalance, leaky test sets (toy classifiers)
  Part 4  Split design            random row split vs. split by group (customer, source) (toy)
  Part 5  Manifest and release gate  dataset version hash, diff between versions, pass/fail gate
  Part 6  (Ollama, optional)      a real model as an annotator: accuracy, self-consistency, and which items need a guideline

WHAT YOU SHOULD LEARN
---------------------
* Agreement is not correctness: annotators following the same wrong rule agree perfectly. Measure kappa AND check a
  gold sample. Ambiguity is usually a guideline problem, fixed by examples and decision rules, not by more annotators.
* Duplicates and leaked test items inflate metrics and increase memorisation. Detection thresholds depend on text
  length and must be tuned on labelled pairs; lexical detectors miss paraphrases.
* Label noise costs accuracy; a smaller clean set can beat a larger noisy one; rare classes need targeted collection.
* Split by the unit that matches deployment (conversation, customer, document), or the test score is optimistic.
* A dataset is a versioned artefact with provenance, licence and privacy fields and a release gate.

HONESTY NOTE
------------
Parts 1-5 run on SYNTHETIC data and simulated annotators with probabilities I chose. Defects in Part 2 are PLANTED, so the
detection rates describe these detectors on these defects, not on real corpora; the 'paraphrases' are random word
replacements, which is exactly why a lexical detector cannot see them. Part 3-4 use a naive Bayes and a 1-nearest-neighbour
classifier as stand-ins for 'a model': the directions of the effects carry over, the sizes do not. Part 6 uses a real model;
I could only test its plumbing against an in-process stand-in, so your run is the first real measurement.

USAGE
-----
    python3 dataset_lab.py --no-llm
    python3 dataset_lab.py                          # + Part 6 (smallest installed chat model)
    python3 dataset_lab.py --gen-model qwen2.5:7b
"""

import argparse
import hashlib
import json
import math
import os
import random
import re
import urllib.error
import urllib.request
import zlib
from collections import Counter, defaultdict

OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://localhost:11434")


def banner(t):
    print("\n" + "=" * 100 + f"\n{t}\n" + "=" * 100)


def mean(xs):
    xs = list(xs)
    return sum(xs) / len(xs)


def pseudo_words(seed, n):
    rng = random.Random(seed)
    cons, vows = "bdfgklmnprstvz", "aeiou"
    out = set()
    while len(out) < n:
        out.add("".join(rng.choice(cons) + rng.choice(vows) for _ in range(rng.choice((2, 3)))))
    return sorted(out)


# ---------------------------------------------------------------------------
# PART 1 — annotation agreement (simulation)
# ---------------------------------------------------------------------------
LAB = ["billing", "shipping", "bug", "account", "other"]
PARTNER = {"billing": "account", "account": "billing", "shipping": "billing", "bug": "account", "other": "bug"}


def cohen_kappa(a, b):
    n = len(a)
    po = sum(x == y for x, y in zip(a, b)) / n
    pe = sum((a.count(c) / n) * (b.count(c) / n) for c in LAB)
    return (po - pe) / (1 - pe) if pe < 1 else 1.0


def fleiss_kappa(rows):
    n, m = len(rows), len(rows[0])
    pj, pi = Counter(), 0.0
    for r in rows:
        cnt = Counter(r)
        pj.update(cnt)
        pi += (sum(v * v for v in cnt.values()) - m) / (m * (m - 1))
    pbar = pi / n
    pe = sum((pj[c] / (n * m)) ** 2 for c in LAB)
    return (pbar - pe) / (1 - pe)


def simulate_annotation(rng, n, p_clear, p_amb, shared_wrong=0.0, amb_frac=0.3, m=3):
    """gold labels, m independent annotators. On ambiguous items an annotator is right with p_amb and otherwise usually picks the
    PARTNER class. With probability shared_wrong an ambiguous item is decided by a misleading rule that ALL annotators follow."""
    gold, ratings, amb = [], [], []
    for _ in range(n):
        g = rng.choices(LAB, weights=[.3, .25, .2, .15, .1])[0]
        a = rng.random() < amb_frac
        forced = a and rng.random() < shared_wrong
        r = []
        for _ in range(m):
            if forced:
                r.append(PARTNER[g])
            elif rng.random() < (p_amb if a else p_clear):
                r.append(g)
            else:
                r.append(PARTNER[g] if rng.random() < 0.7 else rng.choice([c for c in LAB if c != g]))
        gold.append(g), ratings.append(r), amb.append(a)
    return gold, ratings, amb


def part1():
    banner("PART 1 — Annotation: agreement, majority vote, adjudication, and shared mistakes (simulation, 600 items, 3 annotators)")
    print("30% of items are ambiguous. An 'expert adjudicator' is right 97% of the time. Probabilities are mine; the point is the pattern.\n")
    scen = [("v1 vague guideline", 0.95, 0.50, 0.0), ("v2 clarified (examples + decision rules)", 0.95, 0.85, 0.0),
            ("v3 a rule that misleads on 40% of ambiguous items", 0.95, 0.85, 0.4)]
    print(f"{'guideline':<52}{'agree':>7}{'Cohen k':>9}{'Fleiss k':>9}{'1 annotator':>13}{'majority of 3':>15}{'2 + adjudicate':>16}{'labels/item':>13}")
    out = {}
    for name, pc, pa, sw in scen:
        rng = random.Random(42)
        gold, rat, amb = simulate_annotation(rng, 600, pc, pa, sw)
        cols = list(zip(*rat))
        agree = mean(mean(x == y for x, y in zip(cols[i], cols[j])) for i, j in ((0, 1), (0, 2), (1, 2)))
        ck = mean(cohen_kappa(list(cols[i]), list(cols[j])) for i, j in ((0, 1), (0, 2), (1, 2)))
        fk = fleiss_kappa(rat)
        single = mean(r[0] == g for r, g in zip(rat, gold))
        maj = mean((Counter(r).most_common(1)[0][0] if Counter(r).most_common(1)[0][1] > 1 else r[0]) == g for r, g in zip(rat, gold))
        ar = random.Random(7)
        adj_ok = disagree = 0
        for r, g in zip(rat, gold):
            if r[0] == r[1]:
                adj_ok += r[0] == g
            else:
                disagree += 1
                adj_ok += (g if ar.random() < 0.97 else r[0]) == g
        print(f"{name:<52}{agree:>7.2f}{ck:>9.2f}{fk:>9.2f}{single:>13.3f}{maj:>15.3f}{adj_ok / 600:>16.3f}{2 + disagree / 600:>13.2f}")
        out[name] = (fk, maj)
    print("\nv1 -> v2: the same annotators, better guideline: agreement and accuracy rise without any extra labelling cost. v3: agreement stays")
    print("high but accuracy falls: annotators who share a wrong rule agree with each other. Kappa tells you about consistency, a gold sample")
    print("(items checked by an expert) tells you about correctness; you need both. Adjudication spends a third label only where two disagree.")
    print("Rules of thumb for kappa (e.g. 0.6-0.8 'substantial') are conventions, not guarantees; set your own bar per task.")
    return out["v2 clarified (examples + decision rules)"][0]


# ---------------------------------------------------------------------------
# PART 2 — deduplication and decontamination
# ---------------------------------------------------------------------------
P61 = (1 << 61) - 1
_r = random.Random(1)
PERMS = [(_r.randrange(1, P61), _r.randrange(0, P61)) for _ in range(64)]


def norm_text(s):
    return " ".join(re.sub(r"[^a-z0-9 ]+", " ", s.lower()).split())


def shingles(s, k):
    w = norm_text(s).split()
    return {" ".join(w[i:i + k]) for i in range(max(1, len(w) - k + 1))}


def jac(a, b):
    return len(a & b) / len(a | b) if a | b else 0.0


def minhash(sh):
    return [min((a * zlib.crc32(x.encode()) + b) % P61 for x in sh) for a, b in PERMS]


def lsh_candidates(sigs, bands=16, rows=4):
    buckets = defaultdict(list)
    for i, sg in enumerate(sigs):
        for b in range(bands):
            buckets[(b, tuple(sg[b * rows:(b + 1) * rows]))].append(i)
    cand = set()
    for ids in buckets.values():
        for x in range(len(ids)):
            for y in range(x + 1, len(ids)):
                cand.add((ids[x], ids[y]))
    return cand


def build_corpus(rng, words):
    base = [" ".join(rng.choice(words) for _ in range(rng.randint(10, 14))) for _ in range(200)]
    items, kind = list(base), ["base"] * 200
    for i in range(0, 25):  # case/punctuation/whitespace only
        items.append("  " + base[i].upper().replace(" ", ",  ", 1) + "!")
        kind.append("format")
    for i in range(25, 50):  # one word replaced
        w = base[i].split()
        w[rng.randrange(len(w))] = rng.choice(words)
        items.append(" ".join(w))
        kind.append("1 word")
    for i in range(50, 75):  # about 30% of the words replaced
        w = base[i].split()
        for j in rng.sample(range(len(w)), max(1, round(0.3 * len(w)))):
            w[j] = rng.choice(words)
        items.append(" ".join(w))
        kind.append("30% words")
    origin = {200 + j: j for j in range(75)}
    return items, kind, origin


def part2():
    banner("PART 2 — Finding duplicates and test-set leakage (planted cases in a synthetic corpus)")
    rng = random.Random(21)
    words = pseudo_words(31, 600)
    items, kind, origin = build_corpus(rng, words)
    n = len(items)
    print(f"Corpus: 200 distinct items + 75 planted near-copies (25 format-only, 25 one word changed, 25 about 30% of words changed); {n} items.\n")
    print("2a  Exact duplicate rate after normalising case, punctuation and spaces:")
    seen, exact = {}, 0
    for i, t in enumerate(items):
        key = hashlib.sha1(norm_text(t).encode()).hexdigest()
        if key in seen:
            exact += 1
        seen.setdefault(key, i)
    print(f"    {exact} of the 75 planted copies are exact after normalisation (the 25 format-only ones).\n")

    print("2b  Shingle-Jaccard: share of each planted copy type found (pair copy-vs-original reaches the threshold), and false pairs among the other items")
    print(f"{'shingle':>10}{'threshold':>11}{'format':>9}{'1 word':>9}{'30% words':>11}{'false pairs':>13}")
    for k in (1, 2, 3):
        sh = [shingles(t, k) for t in items]
        for th in (0.3, 0.5, 0.7):
            rate = {}
            for typ in ("format", "1 word", "30% words"):
                ids = [i for i in range(n) if kind[i] == typ]
                rate[typ] = mean(jac(sh[i], sh[origin[i]]) >= th for i in ids)
            fp = sum(1 for i in range(n) for j in range(i + 1, n) if j - 200 != i and origin.get(j) != i and origin.get(i) != j
                     and not (origin.get(i) is not None and origin.get(i) == origin.get(j)) and jac(sh[i], sh[j]) >= th)
            print(f"{str(k) + '-word':>10}{th:>11.1f}{rate['format']:>9.2f}{rate['1 word']:>9.2f}{rate['30% words']:>11.2f}{fp:>13}")
    print("\nOn 10-14 word texts a single changed word breaks up to k shingles: with 3-word shingles a one-word edit has Jaccard about 0.5, so a")
    print("0.7 threshold misses it. Choose the shingle size and threshold on LABELLED pairs from your own data (a few hundred), not by default.")

    print("\n2c  MinHash + LSH (64 permutations, 16 bands x 4 rows) vs. comparing every pair (2-word shingles, Jaccard >= 0.5)")
    sh2 = [shingles(t, 2) for t in items]
    brute = {(i, j) for i in range(n) for j in range(i + 1, n) if jac(sh2[i], sh2[j]) >= 0.5}
    cand = lsh_candidates([minhash(s) for s in sh2])
    found = {p for p in cand if jac(sh2[p[0]], sh2[p[1]]) >= 0.5}
    print(f"    all pairs: {n * (n - 1) // 2:,} comparisons -> {len(brute)} duplicate pairs;   LSH: {len(cand)} candidate pairs checked -> {len(found)} found "
          f"(recall {len(found) / max(1, len(brute)):.2f})")
    print("    LSH checks a small fraction of the pairs and misses few; the saving grows with corpus size (all pairs grows with n^2).")

    print("\n2d  Test-set decontamination: 6-word-gram overlap between each training item and the test set")
    rng = random.Random(5)
    test = [" ".join(rng.choice(words) for _ in range(rng.randint(10, 14))) for _ in range(60)]
    syn = {w: rng.choice(words) for w in words}
    train, ttype = [], []
    for i in range(10):
        train.append(test[i]), ttype.append("exact copy")
    for i in range(10, 20):
        w = test[i].split()
        w[rng.randrange(len(w))] = rng.choice(words)
        train.append(" ".join(w)), ttype.append("1 word edited")
    for i in range(20, 30):
        w = test[i].split()
        for j in rng.sample(range(len(w)), round(0.6 * len(w))):
            w[j] = syn[w[j]]
        train.append(" ".join(w)), ttype.append("reworded (60% words)")
    train += [" ".join(rng.choice(words) for _ in range(rng.randint(10, 14))) for _ in range(100)]
    ttype += ["clean"] * 100
    grams = set()
    for t in test:
        w = norm_text(t).split()
        grams |= {tuple(w[i:i + 6]) for i in range(len(w) - 5)}
    print(f"{'planted in training data':<26}{'items':>6}{'flagged by 6-gram overlap':>28}")
    for typ in ("exact copy", "1 word edited", "reworded (60% words)", "clean"):
        ids = [i for i, t in enumerate(ttype) if t == typ]
        flagged = mean(any(tuple(norm_text(train[i]).split()[j:j + 6]) in grams for j in range(max(0, len(norm_text(train[i]).split()) - 5))) for i in ids)
        print(f"{typ:<26}{len(ids):>6}{flagged:>28.2f}")
    print("\nA lexical detector catches copies and light edits and, by construction, cannot see rewording. Real paraphrase leakage needs embedding")
    print("similarity (Week 1 Day 3) against the test set, with a threshold chosen on examples; and the safest test set is one written AFTER training data was fixed.")


# ---------------------------------------------------------------------------
# PART 3 — what bad data costs (toy classifiers)
# ---------------------------------------------------------------------------
C = 6
PRIORS = [0.45, 0.25, 0.15, 0.08, 0.05, 0.02]
SIGNAL = [pseudo_words(100 + c, 5) for c in range(C)]
FILL = pseudo_words(77, 150)


def gen_item(rng, y, extra=()):
    words = [w for w in rng.sample(SIGNAL[y], 2) if rng.random() < 0.85] + list(extra) + [rng.choice(FILL) for _ in range(rng.randint(6, 8))]
    rng.shuffle(words)
    return words


def gen_set(rng, n, priors=PRIORS, noise=0.0, bias=None):
    """bias = (src, dst, p): SYSTEMATIC mislabelling, a share p of class-src items labelled dst (a shared wrong rule)."""
    out = []
    for _ in range(n):
        y = rng.choices(range(C), weights=priors)[0]
        w = gen_item(rng, y)
        lab = rng.choice([c for c in range(C) if c != y]) if rng.random() < noise else y
        if bias and y == bias[0] and rng.random() < bias[2]:
            lab = bias[1]
        out.append((w, lab, y))  # (words, observed label, true label)
    return out


def nb_fit(data):
    wc, cc = [Counter() for _ in range(C)], [0] * C
    for w, y in data:
        cc[y] += 1
        wc[y].update(w)
    vocab = set().union(*(c.keys() for c in wc))
    return wc, cc, [sum(c.values()) for c in wc], len(vocab) or 1


def nb_predict(m, words, uniform_prior=False):
    wc, cc, tot, V = m
    n = sum(cc)
    best, bs = 0, -1e18
    for c in range(C):
        s = 0.0 if uniform_prior else math.log((cc[c] + 1) / (n + C))
        s += sum(math.log((wc[c][w] + 1) / (tot[c] + V)) for w in words)
        if s > bs:
            best, bs = c, s
    return best


def macro_f1(gold, pred):
    f = []
    for c in range(C):
        tp = sum(1 for g, p in zip(gold, pred) if g == p == c)
        fp = sum(1 for g, p in zip(gold, pred) if p == c and g != c)
        fn = sum(1 for g, p in zip(gold, pred) if g == c and p != c)
        f.append(2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0)
    return mean(f)


def evaluate_nb(train, test, uniform_prior=False):
    m = nb_fit([(w, y) for w, y, _ in train])
    pred = [nb_predict(m, w, uniform_prior) for w, _, _ in test]
    gold = [t for _, _, t in test]
    return mean(p == g for p, g in zip(pred, gold)), macro_f1(gold, pred), pred, gold


def knn1(train, words):
    ws = set(words)
    best, bj = 0, -1
    for w, y, _ in train:
        j = jac(ws, set(w))
        if j > bj:
            best, bj = y, j
    return best


def part3():
    banner("PART 3 — What bad data costs: label noise, quantity vs. quality, rare classes, leaky test sets (toy classifiers, mean of 5 seeds)")
    seeds = range(5)
    print(f"Task: {C} classes with priors {PRIORS}; each item has up to 2 class words among 6-8 filler words. Models: naive Bayes and 1-nearest-neighbour.")
    print("Test sets always carry the TRUE labels. Noise = share of training labels replaced by a random wrong label.\n")

    print("3a  Label noise (n=600 training items)")
    print(f"{'noise':>7}{'accuracy':>10}{'macro-F1':>10}{'rare-class recall (2% class)':>31}")
    for noise in (0.0, 0.1, 0.2, 0.3, 0.4):
        r = []
        for s in seeds:
            tr, te = gen_set(random.Random(s), 600, noise=noise), gen_set(random.Random(500 + s), 1500)
            acc, f1, pred, gold = evaluate_nb(tr, te)
            rare = [p == g for p, g in zip(pred, gold) if g == 5]
            r.append((acc, f1, mean(rare) if rare else 0.0))
        print(f"{noise:>7.0%}{mean(x[0] for x in r):>10.3f}{mean(x[1] for x in r):>10.3f}{mean(x[2] for x in r):>31.3f}")

    print("\n3b  Quantity vs. quality: small clean set, large set with RANDOM wrong labels, large set with a SYSTEMATIC mislabelling rule")
    print(f"{'training set':<62}{'accuracy':>10}{'macro-F1':>10}")
    for name, n, noise, bias in (("150 items, clean", 150, 0.0, None), ("600 items, 20% random wrong labels", 600, 0.2, None),
                                 ("1,500 items, 30% random wrong labels", 1500, 0.3, None),
                                 ("1,500 items, 60% of class-1 items labelled class 0 (shared rule)", 1500, 0.0, (1, 0, 0.6)),
                                 ("1,500 items, clean", 1500, 0.0, None)):
        r = []
        for s in seeds:
            acc, f1, _, _ = evaluate_nb(gen_set(random.Random(s), n, noise=noise, bias=bias), gen_set(random.Random(500 + s), 1500))
            r.append((acc, f1))
        print(f"{name:<62}{mean(x[0] for x in r):>10.3f}{mean(x[1] for x in r):>10.3f}")
    print("Random errors are partly averaged out by more data (naive Bayes is a robust learner; a model that can memorise, such as a fine-tuned")
    print("LLM, is less forgiving). A systematic error is learned as if it were the truth: here it costs more than 30% random noise on 10x the")
    print("data of the clean set, and adding more rows of the same mislabelled kind would not repair it.")

    print("\n3c  Rare classes: natural mix vs. targeted collection (clean labels; test set has the natural mix)")
    print(f"{'training set':<52}{'accuracy':>10}{'macro-F1':>10}{'recall of 2% class':>20}")
    for name, parts in (("1,000 items, natural mix", [(1000, PRIORS)]),
                        ("600 items, 100 per class (targeted)", [(600, [1] * C)]),
                        ("1,000 natural + 150 each for the 3 rarest classes", [(1000, PRIORS), (150, [0, 0, 0, 1, 0, 0]), (150, [0, 0, 0, 0, 1, 0]), (150, [0, 0, 0, 0, 0, 1])])):
        r = []
        for s in seeds:
            rng = random.Random(s)
            tr = [x for n, pri in parts for x in gen_set(rng, n, priors=pri)]
            te = gen_set(random.Random(500 + s), 3000)
            acc, f1, pred, gold = evaluate_nb(tr, te)
            rare = [p == g for p, g in zip(pred, gold) if g == 5]
            r.append((acc, f1, mean(rare)))
        print(f"{name:<52}{mean(x[0] for x in r):>10.3f}{mean(x[1] for x in r):>10.3f}{mean(x[2] for x in r):>20.3f}")
    print("Collecting more of the rare classes raises their recall; watch accuracy on the natural mix, because a balanced training set also shifts the")
    print("model's prior. Decide which metric the product needs (overall accuracy, or no class below a floor) before choosing the mix.")

    print("\n3d  Leaky test set: 1-nearest-neighbour (memorises) and naive Bayes, n=300 training items")
    print(f"{'test set':<48}{'1-NN accuracy':>15}{'naive Bayes accuracy':>22}")
    rows = {"clean": [], "half of the test items are copies of training items": []}
    for s in seeds:
        rng = random.Random(s)
        tr = gen_set(rng, 300)
        clean = gen_set(random.Random(900 + s), 300)
        leaky = clean[:150] + [(list(w), y, t) for w, y, t in rng.sample(tr, 150)]
        m = nb_fit([(w, y) for w, y, _ in tr])
        for name, te in (("clean", clean), ("half of the test items are copies of training items", leaky)):
            rows[name].append((mean(knn1(tr, w) == t for w, _, t in te), mean(nb_predict(m, w) == t for w, _, t in te)))
    for name, r in rows.items():
        print(f"{name:<48}{mean(x[0] for x in r):>15.3f}{mean(x[1] for x in r):>22.3f}")
    print("\nHigher-capacity models profit more from leakage, so a leaky test set flatters exactly the models that memorise. Deduplicate against")
    print("the test set (Part 2) before every evaluation, and keep a test set that never touched the data-collection process.")


# ---------------------------------------------------------------------------
# PART 4 — split design
# ---------------------------------------------------------------------------
def gen_groups(rng, ngroups=30, per_group=50):
    sig = pseudo_words(555, ngroups * 2)
    rows = []
    for g in range(ngroups):
        dom = rng.randrange(C)
        for _ in range(per_group):
            y = dom if rng.random() < 0.7 else rng.randrange(C)
            words = [w for w in rng.sample(SIGNAL[y], 2) if rng.random() < 0.6] + [sig[2 * g], sig[2 * g + 1]][: rng.randint(1, 2)] \
                + [rng.choice(FILL) for _ in range(rng.randint(6, 8))]
            rng.shuffle(words)
            rows.append((words, y, g))
    return rows


def part4():
    banner("PART 4 — Split design: random rows vs. held-out groups (customers/sources) (toy, mean of 8 seeds)")
    print("30 customers, 50 items each. Each customer has its own jargon words and mostly one kind of request, as real sources do.\n")
    res = defaultdict(list)
    for s in range(8):
        rng = random.Random(s)
        rows = gen_groups(rng)
        idx = list(range(len(rows)))
        rng.shuffle(idx)
        cut = int(0.7 * len(rows))
        tr = [rows[i] for i in idx[:cut]]
        te = [rows[i] for i in idx[cut:]]
        m = nb_fit([(w, y) for w, y, _ in tr])
        res["random row split"].append(mean(nb_predict(m, w) == y for w, y, _ in te))
        gids = list(range(30))
        rng.shuffle(gids)
        trg = set(gids[:20])
        tr = [r for r in rows if r[2] in trg]
        te = [r for r in rows if r[2] not in trg]
        m = nb_fit([(w, y) for w, y, _ in tr])
        res["split by customer (new customers in test)"].append(mean(nb_predict(m, w) == y for w, y, _ in te))
    for name, v in res.items():
        print(f"{name:<46} accuracy {mean(v):.3f}  (min {min(v):.3f}, max {max(v):.3f})")
    print("\nWith a random split the model sees the same customers in training and test, and customer-specific words predict labels; the")
    print("score estimates performance on EXISTING customers. If production serves new customers (or new documents, or later dates), split by")
    print("that unit. Time-based data: train on the past, test on the future. Also keep every turn of one conversation on one side of the split.")


# ---------------------------------------------------------------------------
# PART 5 — manifest, versions, release gate
# ---------------------------------------------------------------------------
EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+")
PHONE = re.compile(r"\b\d{3}[-. ]\d{3}[-. ]\d{4}\b")


def make_rows():
    rng = random.Random(8)
    words = pseudo_words(41, 300)
    rows = []
    for i in range(600):
        y = rng.choices(range(C), weights=PRIORS)[0]
        text = " ".join(gen_item(rng, y))
        if i in (13, 90, 301):
            text += " contact anna.meyer@example.com"
        src = rng.choices(["support_logs", "synthetic", "vendor_x"], weights=[.6, .3, .1])[0]
        lic = {"support_logs": "internal", "synthetic": "generated", "vendor_x": "unknown" if i % 4 == 0 else "cc-by"}[src]
        rows.append({"id": i, "text": text, "label": y, "source": src, "license": lic})
    return rows


def manifest(rows):
    canon = "\n".join(json.dumps(r, sort_keys=True) for r in sorted(rows, key=lambda r: r["id"]))
    return {"rows": len(rows), "sha256": hashlib.sha256(canon.encode()).hexdigest()[:16],
            "labels": dict(sorted(Counter(r["label"] for r in rows).items())), "sources": dict(Counter(r["source"] for r in rows)),
            "unknown_license": sum(r["license"] == "unknown" for r in rows),
            "pii_rows": sum(bool(EMAIL.search(r["text"]) or PHONE.search(r["text"])) for r in rows)}


def part5(kappa):
    banner("PART 5 — A dataset is a versioned artefact: manifest, diff between versions, release gate")
    rows = make_rows()
    m1 = manifest(rows)
    print("v1 manifest:", json.dumps(m1))
    rows2 = [dict(r) for r in rows if r["id"] % 50 != 0]  # remove 12 rows
    for r in rows2:
        if r["id"] in (5, 6, 7):
            r["label"] = (r["label"] + 1) % C  # relabel 3 rows
    m2 = manifest(rows2)
    ids1, ids2 = {r["id"]: r for r in rows}, {r["id"]: r for r in rows2}
    print("v2 manifest:", json.dumps(m2))
    print(f"diff v1 -> v2: removed {len(ids1.keys() - ids2.keys())} rows, relabelled {sum(1 for i in ids2 if ids1[i]['label'] != ids2[i]['label'])} rows; "
          f"hash {m1['sha256']} -> {m2['sha256']} (any change to any row changes the hash)\n")
    counts = Counter(r["label"] for r in rows)
    mx = max(counts.values())
    texts = {norm_text(r["text"]) for r in rows}
    checks = [("licence unknown on 0 rows", m1["unknown_license"] == 0, f"{m1['unknown_license']} rows"),
              ("no personal data patterns", m1["pii_rows"] == 0, f"{m1['pii_rows']} rows"),
              ("exact duplicates under 1%", (len(rows) - len(texts)) / len(rows) < 0.01, f"{len(rows) - len(texts)} rows"),
              ("every class has at least 30 rows", min(counts.values()) >= 30, f"smallest class {min(counts.values())} rows"),
              ("annotator agreement (Fleiss kappa) at least 0.60", kappa >= 0.60, f"kappa {kappa:.2f} (Part 1, v2)"),
              ("no class larger than 20x the smallest", mx / min(counts.values()) <= 20, f"ratio {mx / min(counts.values()):.1f}")]
    print(f"{'release gate (example thresholds, set your own)':<54}{'result':>8}   detail")
    for name, ok, detail in checks:
        print(f"{name:<54}{'PASS' if ok else 'FAIL':>8}   {detail}")
    print(f"\nGate result: {'PASS' if all(c[1] for c in checks) else 'FAIL: fix or document an exception before training'}. A dataset that fails here is not 'almost ready'; the")
    print("failing rows (unknown licence, personal data, rare classes) are data you cannot lawfully or usefully train on. Store the manifest with")
    print("the model: dataset hash, code version, hyper-parameters and base id are what make a training run reproducible and auditable.")


# ---------------------------------------------------------------------------
# PART 6 — a real model as annotator
# ---------------------------------------------------------------------------
LABELS6 = ["billing", "shipping", "bug", "account", "feature", "cancel"]
ITEMS6 = [  # (text, gold, alternative label that a reasonable annotator might also choose, or None)
    ("I was charged twice for this month", "billing", None), ("Why did my invoice go up", "billing", None), ("The refund has not reached my card", "billing", None),
    ("Please send me a receipt for last payment", "billing", None), ("My coupon code was not applied at checkout", "billing", None),
    ("My package has not arrived after two weeks", "shipping", None), ("The tracking page says delivered but I got nothing", "shipping", None),
    ("Can I change the delivery address", "shipping", None), ("The parcel came with a broken box", "shipping", None),
    ("The app crashes when I open settings", "bug", None), ("Search returns an empty page", "bug", None), ("Export to CSV produces a corrupted file", "bug", None),
    ("The button does nothing on Safari", "bug", None), ("Notifications arrive twice", "bug", None),
    ("I forgot my password", "account", None), ("How do I change my email address", "account", None), ("My profile photo will not upload", "account", None),
    ("Please merge my two accounts", "account", None), ("I want to enable two factor login", "account", None),
    ("It would be great to have a dark mode", "feature", None), ("Can you add an export to PDF", "feature", None), ("Please support single sign on", "feature", None),
    ("A calendar integration would help our team", "feature", None), ("I wish I could schedule reports", "feature", None),
    ("Please cancel my subscription", "cancel", None), ("How do I close my account and stop all payments", "cancel", None),
    ("I do not want to renew next month", "cancel", None), ("End my plan today", "cancel", None),
    ("I was charged twice after I cancelled", "billing", "cancel"), ("I cannot log in to see my invoice", "account", "billing"),
    ("The app crashes when I update my payment method", "bug", "billing"), ("Please add a way to cancel from the mobile app", "feature", "cancel"),
    ("My parcel arrived damaged and I want my money back", "shipping", "billing"), ("Why did the delivery fee change", "shipping", "billing"),
    ("The password reset email never arrives", "account", "bug"), ("The reset link opens a blank page", "bug", "account"),
]
SCHEMA6 = {"type": "object", "required": ["label"], "additionalProperties": False, "properties": {"label": {"enum": LABELS6}}}
EMBED_HINTS = ("embed", "bge", "minilm", "e5", "gte", "arctic")


def http_json(path, payload=None, timeout=300):
    data = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(OLLAMA_URL + path, data, {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def llm_label(model, text, temperature, seed):
    prompt = ("Classify the customer message into exactly one label: " + ", ".join(LABELS6) + '. Reply as JSON {"label": ...}.\n'
              f"\nMessage: {text}\nLabel:")
    r = http_json("/api/generate", {"model": model, "prompt": prompt, "stream": False, "format": SCHEMA6,
                                    "options": {"temperature": temperature, "seed": seed, "num_predict": 20}})
    try:
        return json.loads(r.get("response", "")).get("label")
    except (json.JSONDecodeError, AttributeError):
        return None


def part6(model):
    banner(f"PART 6 — A real model ('{model}') as annotator: accuracy, self-consistency, and where the guideline is missing")
    amb = [i for i, (_, _, alt) in enumerate(ITEMS6) if alt]
    clear = [i for i in range(len(ITEMS6)) if i not in amb]
    print(f"{len(ITEMS6)} support messages: {len(clear)} clear and {len(amb)} deliberately ambiguous (a second label is also reasonable). 72 calls.\n")
    runs = {"temp 0": [llm_label(model, t, 0.0, 1) for t, _, _ in ITEMS6], "temp 0.8, seed 1": [llm_label(model, t, 0.8, 1) for t, _, _ in ITEMS6]}
    gold = [g for _, g, _ in ITEMS6]
    print(f"{'run':<20}{'accuracy, clear':>17}{'accuracy, ambiguous':>21}{'gold or alternative, ambiguous':>32}")
    for name, pred in runs.items():
        a1 = mean(pred[i] == gold[i] for i in clear)
        a2 = mean(pred[i] == gold[i] for i in amb)
        a3 = mean(pred[i] in (gold[i], ITEMS6[i][2]) for i in amb)
        print(f"{name:<20}{a1:>17.2f}{a2:>21.2f}{a3:>32.2f}")
    p0, p1 = runs["temp 0"], runs["temp 0.8, seed 1"]
    print(f"\nself-agreement between the two runs: clear items {mean(p0[i] == p1[i] for i in clear):.2f}, ambiguous items {mean(p0[i] == p1[i] for i in amb):.2f}")
    print("\nItems where the model disagrees with the gold label (temp 0):")
    for i, (t, g, alt) in enumerate(ITEMS6):
        if p0[i] != g:
            print(f"  {'[ambiguous] ' if alt else '[clear]     '}{t!r}: gold {g}, model {p0[i]}" + (f" (alternative {alt})" if alt else ""))
    print("\nQuestions to answer from YOUR numbers: where does the model disagree with itself or with the gold label? Are those clear items (a model")
    print("limit or a wrong gold label: check the item) or ambiguous ones (a guideline gap: write a decision rule and add an example)? An LLM can")
    print("pre-label for humans to correct (Day 5), but its labels need the same agreement and gold-sample checks as any annotator.")


def main():
    ap = argparse.ArgumentParser(description="Dataset engineering lab")
    ap.add_argument("--no-llm", action="store_true", help="skip Part 6 (Ollama)")
    ap.add_argument("--gen-model", help="Ollama chat model for Part 6")
    args = ap.parse_args()
    kappa = part1()
    part2()
    part3()
    part4()
    part5(kappa)
    if args.no_llm:
        return
    try:
        models = http_json("/api/tags", timeout=5).get("models", [])
    except (urllib.error.URLError, TimeoutError, OSError):
        print("\n[!] Ollama not reachable — skipping Part 6.")
        return
    chat = sorted((m for m in models if m.get("size", 0) < 20e9 and not any(h in m["name"].lower() for h in EMBED_HINTS)),
                  key=lambda m: m.get("size", 0))
    model = args.gen_model or (chat[0]["name"] if chat else None)
    if not model:
        print("\n[!] No chat model installed — `ollama pull qwen2.5:7b`, then re-run Part 6.")
        return
    try:
        part6(model)
    except (urllib.error.URLError, TimeoutError, OSError) as e:
        print(f"\n[!] Part 6 failed: {e}")


if __name__ == "__main__":
    main()
