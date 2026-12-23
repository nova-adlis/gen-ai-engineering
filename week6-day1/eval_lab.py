#!/usr/bin/env python3
"""
Lab W6-D1: Evaluating and comparing models — benchmarks, metrics, statistics, human/judge evaluation, regression gates
====================================================================================================================

OBJECTIVE
---------
You fine-tuned a model. Is it better? Better at what, for whom, by how much, and how sure are you? This lab measures what makes
an evaluation trustworthy, and how it goes wrong.

  Part 1  Benchmarks vs. your task   a public-benchmark ranking that inverts on your task; contamination (simulation)
  Part 2  Metric validity            exact match, normalised match, contains, token F1 and a task checker vs. human judgement (real code, 32 pairs)
  Part 3  Statistics                 interval width, minimum detectable effect, paired vs. unpaired power, winner's curse, run-to-run noise (simulation)
  Part 4  Human and judge evaluation pairwise votes, Bradley-Terry ratings with uncertainty, judge position and length bias (simulation)
  Part 5  Regression suite + gate    base vs. fine-tuned across slices, retention and critical sets, flaky items, release decision (simulation)
  Part 6  Model comparison table     quality, latency, cost per successful task, Pareto frontier, quality gate (assumed numbers)
  Part 7  (Ollama, optional)         a real model (or two) on 20 checkable tasks: per-slice accuracy, run-to-run flakiness, paired comparison

WHAT YOU SHOULD LEARN
---------------------
* A public benchmark measures what its items measure, not what your task needs; scores can be inflated by contamination.
* The metric is part of the experiment: a metric that disagrees with humans produces confident, wrong conclusions.
* With a few hundred items a 3-5 point difference is often noise. Compare systems PAIRED, on the same items, report intervals,
  repeat stochastic runs, and confirm winners on fresh data.
* Human preferences need many votes; an LLM judge has position and length biases you can measure and reduce.
* A release gate checks every slice, a retention suite and a critical set, not just the average.
* Compare on quality, latency and cost together.

HONESTY NOTE
------------
Part 2 is real code on 32 hand-written (gold, prediction) pairs with human labels I wrote; they are illustrative, not a sample of any
real model's output. Parts 1 and 3-6 are SIMULATIONS: skill levels, bias sizes, error rates, latencies and prices are ASSUMED by me.
They show mechanisms and orders of magnitude, not what a particular model does. Part 7 uses a real model; I could only test its
plumbing against an in-process stand-in, so your run is the first real measurement.

USAGE
-----
    python3 eval_lab.py --no-llm
    python3 eval_lab.py                              # + Part 7 (the two smallest installed chat models)
    python3 eval_lab.py --models qwen2.5:7b,llama3.2:3b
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
from statistics import NormalDist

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


def sigmoid(x):
    return 1 / (1 + math.exp(-x))


def wilson(k, n, z=1.96):
    if n == 0:
        return 0.0, 1.0
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def paired_bootstrap(diffs, reps=2000, seed=0):
    """diffs = per-item score differences (new minus old). Returns (mean, 2.5%, 97.5%) of the mean difference."""
    rng = random.Random(seed)
    n = len(diffs)
    ms = sorted(mean(rng.choices(diffs, k=n)) for _ in range(reps))
    return mean(diffs), ms[int(0.025 * reps)], ms[int(0.975 * reps) - 1]


def sign_test_p(fixed, broken):
    """Exact two-sided sign test (McNemar) on the discordant pairs."""
    m = fixed + broken
    if m == 0:
        return 1.0
    k = min(fixed, broken)
    return min(1.0, 2 * sum(math.comb(m, i) for i in range(k + 1)) / 2 ** m)


def kappa2(a, b):
    """Cohen's kappa for two binary label lists."""
    n = len(a)
    po = sum(x == y for x, y in zip(a, b)) / n
    pa, pb = sum(a) / n, sum(b) / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    return (po - pe) / (1 - pe) if pe < 1 else 1.0


# ---------------------------------------------------------------------------
# PART 1 — benchmarks vs. your task; contamination (simulation)
# ---------------------------------------------------------------------------
ABIL = ["knowledge", "reasoning", "format", "domain"]
SKILL = {"general-large": [1.6, 1.4, 0.0, -0.6], "tuned-small": [0.4, 0.2, 1.8, 1.6]}   # ASSUMED skills, in logit units
BENCH_MIX = [0.4, 0.4, 0.1, 0.1]      # what the public benchmark mostly tests
TASK_MIX = [0.1, 0.1, 0.3, 0.5]       # what YOUR task needs


def sample_items(rng, n, mix):
    return [(rng.choices(range(4), weights=mix)[0], rng.gauss(0, 1)) for _ in range(n)]   # (ability, difficulty)


def accuracy(rng, skill, items, memorised=()):
    ok = []
    for i, (a, d) in enumerate(items):
        ok.append(1 if i in memorised else int(rng.random() < sigmoid(skill[a] - d)))
    return mean(ok)


def part1():
    banner("PART 1 — A public benchmark vs. your task, and contamination (simulation, 3,000 items per test)")
    print("Each model has an ASSUMED skill per ability (knowledge, reasoning, format, domain). The benchmark mixes abilities 40/40/10/10;\n"
          "your task mixes them 10/10/30/50. An item is passed with probability sigmoid(skill - difficulty).\n")
    rng = random.Random(8)
    bench, task = sample_items(rng, 3000, BENCH_MIX), sample_items(rng, 3000, TASK_MIX)
    memo = set(rng.sample(range(3000), 1050))   # 35% of benchmark items were seen in training
    rows = [("general-large", SKILL["general-large"], ()), ("tuned-small", SKILL["tuned-small"], ()),
            ("tuned-small, contaminated", SKILL["tuned-small"], memo)]
    print(f"{'model':<28}{'public benchmark':>18}{'benchmark, reworded':>21}{'YOUR task':>12}")
    for name, sk, mem in rows:
        print(f"{name:<28}{accuracy(random.Random(1), sk, bench, mem):>18.3f}{accuracy(random.Random(2), sk, bench):>21.3f}"
              f"{accuracy(random.Random(3), sk, task):>12.3f}")
    print("\n'benchmark, reworded' = the same items with memorised answers no longer helping. Contamination lifts the original score only.")


# ---------------------------------------------------------------------------
# PART 2 — metric validity (real code, hand-written pairs)
# ---------------------------------------------------------------------------
PAIRS = [  # (gold, prediction, human says correct)
    ("1250", "1250", 1), ("1250", "$1,250.00", 1), ("1250", "1250 USD", 1), ("1250", "1,205", 0), ("42", "forty-two", 1), ("42", "42.0", 1),
    ("42", "The answer is 42.", 1), ("3.5", "3.50", 1), ("3.5", "35", 0), ("-7", "minus 7", 1), ("0.25", "25%", 1),
    ("7", "17", 0), ("12", "I computed 120", 0), ("100", "1000", 0),
    ("Anna Schmidt", "Anna Schmidt", 1), ("Anna Schmidt", "anna schmidt", 1), ("Anna Schmidt", "Schmidt, Anna", 1), ("Anna Schmidt", "Anna Schmitt", 0),
    ("Acme Corp", "Acme Corporation", 1), ("Acme Corp", "Apex Corp", 0),
    ("2025-03-01", "March 1, 2025", 1), ("2025-03-01", "1 March 2025", 1), ("2025-03-01", "2025-01-03", 0), ("2025-03-01", "2025/03/01", 1),
    ("Paris", "Paris", 1), ("yes", "Yes.", 1), ("yes", "No.", 0), ("yes", "Yes, absolutely.", 1),
    ("Paris", "The capital of France is Paris", 1), ("Paris", "Paris is not the capital", 0), ("Paris", "Lyon or Paris", 0),
    ("reset the password using the link in the email", "use the link in the email to reset your password", 1),
    ("reset the password using the link in the email", "do not reset the password using the link in the email", 0),
    ("reset the password using the link in the email", "contact support", 0),
    ("the plan renews every year on the first of March", "your plan renews each year on 1 March", 1),
    ("the plan renews every year on the first of March", "the plan renews every month on the first of March", 0),
]
ONES = {w: i for i, w in enumerate("zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen "
                                   "sixteen seventeen eighteen nineteen".split())}
TENS = {w: 10 * (i + 2) for i, w in enumerate("twenty thirty forty fifty sixty seventy eighty ninety".split())}
MONTHS = {m: i + 1 for i, m in enumerate("january february march april may june july august september october november december".split())}


def norm(s):
    """SQuAD-style normalisation: lowercase, drop punctuation, drop articles, collapse spaces."""
    s = re.sub(r"[^\w\s]", "", s.lower())
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def f1(gold, pred):
    g, p = norm(gold).split(), norm(pred).split()
    common = sum((Counter(g) & Counter(p)).values())
    if not common:
        return 0.0
    pr, rc = common / len(p), common / len(g)
    return 2 * pr * rc / (pr + rc)


def parse_number(text):
    t = text.lower().strip()
    neg = t.startswith("minus ") or bool(re.match(r"^-\s*\d", t))
    t = t.replace("minus ", "")
    m = re.search(r"(\d[\d,]*\.?\d*)\s*(%)?", t)
    if m:
        v = float(m.group(1).replace(",", ""))
        v = v / 100 if m.group(2) else v
        return -v if neg else v
    words = re.split(r"[\s-]+", t)
    total, found = 0, False
    for w in words:
        if w in TENS:
            total, found = total + TENS[w], True
        elif w in ONES:
            total, found = total + ONES[w], True
    return (-total if neg else total) if found else None


def parse_date(text):
    t = text.lower().replace(",", " ")
    m = re.search(r"(\d{4})[-/](\d{1,2})[-/](\d{1,2})", t)
    if m:
        return tuple(int(x) for x in m.groups())
    m = re.search(r"([a-z]+)\s+(\d{1,2})\s+(\d{4})", t)
    if m and m.group(1) in MONTHS:
        return (int(m.group(3)), MONTHS[m.group(1)], int(m.group(2)))
    m = re.search(r"(\d{1,2})\s+([a-z]+)\s+(\d{4})", t)
    if m and m.group(2) in MONTHS:
        return (int(m.group(3)), MONTHS[m.group(2)], int(m.group(1)))
    return None


def m_exact(g, p):
    return g == p


def m_norm(g, p):
    return norm(g) == norm(p)


def m_contains(g, p):
    return norm(g) in norm(p)


def m_f1(g, p):
    return f1(g, p) >= 0.6


def m_task(g, p):
    """A task-specific checker: numbers compared as numbers, dates as dates, everything else by normalised match."""
    gn = parse_number(g) if re.fullmatch(r"-?\d[\d,]*\.?\d*", g.strip()) else None
    if gn is not None:
        pn = [parse_number(x) for x in re.findall(r"-?\$?\d[\d,]*\.?\d*%?|minus \d+|[a-z]+-?[a-z]*", p.lower())]
        return any(x is not None and abs(x - gn) < 1e-9 for x in pn) and len([x for x in pn if x is not None]) == 1
    gd = parse_date(g)
    if gd is not None:
        return parse_date(p) == gd
    return norm(g) == norm(p)


def part2():
    banner("PART 2 — Metric validity: does the metric agree with a human? (real code, hand-written pairs)")
    print(f"Each of the {len(PAIRS)} pairs is (gold answer, model answer) with a human verdict I wrote. A metric is itself a classifier of 'correct'; measure it.\n")
    human = [h for _, _, h in PAIRS]
    metrics = [("exact match", m_exact), ("normalised match (SQuAD-style)", m_norm), ("normalised 'contains gold'", m_contains),
               ("token F1 >= 0.6", m_f1), ("task checker (numbers, dates, else normalised)", m_task)]
    print(f"Human verdict: {sum(human)} of {len(PAIRS)} correct ({mean(human):.0%}).\n")
    print(f"{'metric':<48}{'says correct':>13}{'false accepts':>15}{'false rejects':>15}{'agreement':>11}{'kappa':>8}")
    verdicts = {}
    for name, f in metrics:
        v = [int(f(g, p)) for g, p, _ in PAIRS]
        verdicts[name] = v
        fa = sum(1 for a, h in zip(v, human) if a and not h)
        fr = sum(1 for a, h in zip(v, human) if not a and h)
        print(f"{name:<48}{sum(v):>7} ({mean(v):>4.0%}){fa:>15}{fr:>15}{mean(a == h for a, h in zip(v, human)):>11.2f}{kappa2(v, human):>8.2f}")
    print("\nExamples of mistakes:")
    for name, key in [("normalised match", "normalised match (SQuAD-style)"), ("contains gold", "normalised 'contains gold'"), ("token F1", "token F1 >= 0.6")]:
        for (g, p, h), a in zip(PAIRS, verdicts[key]):
            if a and not h:
                print(f"  {name:<16} FALSE ACCEPT  gold {g!r:<28} model {p!r}")
                break
    for (g, p, h), a in zip(PAIRS, verdicts["task checker (numbers, dates, else normalised)"]):
        if h and not a:
            print(f"  {'task checker':<16} FALSE REJECT  gold {g!r:<28} model {p!r}")
            break


# ---------------------------------------------------------------------------
# PART 3 — statistics (simulation)
# ---------------------------------------------------------------------------
def solve_shift(offsets, target):
    lo, hi = -8.0, 8.0
    for _ in range(50):
        mid = (lo + hi) / 2
        if mean(sigmoid(mid + o) for o in offsets) < target:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def mde_per_group(p, delta, alpha=0.05, power=0.8):
    z = NormalDist().inv_cdf
    return 2 * (z(1 - alpha / 2) + z(power)) ** 2 * p * (1 - p) / delta ** 2


def part3():
    banner("PART 3 — Statistics: how many items, paired vs. unpaired, winner's curse, run-to-run noise (simulation)")
    print("3a. How wide is the uncertainty? Accuracy 0.80, 95% Wilson interval:\n")
    print(f"    {'items':>6}{'interval':>20}{'half-width':>13}")
    for n in (30, 100, 300, 1000, 3000):
        lo, hi = wilson(round(0.8 * n), n)
        print(f"    {n:>6}   [{lo:.3f}, {hi:.3f}]{(hi - lo) / 2:>13.3f}")
    print("\n    Items needed PER SYSTEM to detect a true difference of delta at accuracy 0.80 (independent samples, 80% power, 5% two-sided):\n")
    print(f"    {'delta':>7}{'items per system':>20}")
    for d in (0.02, 0.05, 0.10):
        print(f"    {d:>7.2f}{mde_per_group(0.8, d):>20.0f}")

    nd = NormalDist()
    pop = [nd.inv_cdf((i + 0.5) / 2000) * 2.5 for i in range(2000)]   # item difficulties (shared by both models); ASSUMED spread
    sA = solve_shift([-d for d in pop], 0.78)
    sB = solve_shift([-d for d in pop], 0.83)
    rng = random.Random(30)
    yb_items = [rng.choice(pop) for _ in range(20000)]
    ya = [rng.random() < sigmoid(sA - x) for x in yb_items]
    yb = [rng.random() < sigmoid(sB - x) for x in yb_items]
    pa, pb = mean(ya), mean(yb)
    phi = (mean(u and v for u, v in zip(ya, yb)) - pa * pb) / math.sqrt(pa * (1 - pa) * pb * (1 - pb))
    print(f"\n3b. Paired vs. unpaired comparison. Two models with true accuracy {pa:.2f} and {pb:.2f} answer the SAME items; item difficulty is shared, so their\n"
          f"    correctness is correlated (phi = {phi:.2f}; ASSUMED difficulty spread). 400 simulated experiments per row. 'Equal models' = both {pa:.2f}, to see false positives.\n")
    print(f"    {'items':>6}{'power: unpaired z-test':>26}{'power: paired sign test':>26}{'false positives: unpaired':>28}{'paired':>9}")
    rng = random.Random(31)
    for n in (100, 300, 1000):
        hits_u = hits_p = fp_u = fp_p = 0
        for _ in range(400):
            d = [rng.choice(pop) for _ in range(n)]
            a = [rng.random() < sigmoid(sA - x) for x in d]
            b = [rng.random() < sigmoid(sB - x) for x in d]
            c = [rng.random() < sigmoid(sA - x) for x in d]
            for x, y, hu, hp in ((a, b, "hits_u", "hits_p"), (a, c, "fp_u", "fp_p")):
                p1, p2 = mean(x), mean(y)
                pool = (sum(x) + sum(y)) / (2 * n)
                se = math.sqrt(2 * pool * (1 - pool) / n) or 1e-9
                sig_u = abs(p2 - p1) / se > 1.96
                fixed = sum(1 for u, v in zip(x, y) if v and not u)
                broken = sum(1 for u, v in zip(x, y) if u and not v)
                sig_p = sign_test_p(fixed, broken) < 0.05
                if hu == "hits_u":
                    hits_u += sig_u
                    hits_p += sig_p
                else:
                    fp_u += sig_u
                    fp_p += sig_p
        print(f"    {n:>6}{hits_u / 400:>26.2f}{hits_p / 400:>26.2f}{fp_u / 400:>28.2f}{fp_p / 400:>9.2f}")

    print("\n3c. Winner's curse. 20 variants that are ALL truly 0.80. Pick the best on a dev set of 100 items, then test it on 100 fresh items (400 trials):")
    rng = random.Random(32)
    best, held, sig = [], [], 0
    for _ in range(400):
        devs = [sum(rng.random() < 0.8 for _ in range(100)) for _ in range(20)]
        i = max(range(20), key=lambda j: devs[j])
        best.append(devs[i] / 100)
        held.append(sum(rng.random() < 0.8 for _ in range(100)) / 100)
        base = devs[0]
        z = (devs[i] - base) / math.sqrt(2 * 100 * 0.8 * 0.2) if i != 0 else 0
        sig += z > 1.96
    print(f"    mean dev score of the chosen variant {mean(best):.3f}; its held-out score {mean(held):.3f}; "
          f"the chosen variant looks 'significantly' better than variant 0 on dev in {sig / 400:.0%} of trials")

    print("\n3d. Run-to-run noise. One model, 100 items, temperature > 0: each item has its own pass probability (mean about 0.75), every run re-samples.")
    rng = random.Random(33)
    p_item = [sigmoid(1.5 + rng.gauss(0, 1.5)) for _ in range(100)]
    runs = [mean(rng.random() < p for p in p_item) for _ in range(5)]
    many = [mean(rng.random() < p for p in p_item) for _ in range(2000)]
    print(f"    five runs of the SAME model: {', '.join(f'{r:.2f}' for r in runs)}  (range {max(runs) - min(runs):.2f}); over 2,000 runs the score has std {std(many):.3f}")
    for k in (1, 5):
        big = 0
        for _ in range(1000):
            x = mean(mean(rng.random() < p for p in p_item) for _ in range(k))
            y = mean(mean(rng.random() < p for p in p_item) for _ in range(k))
            big += abs(x - y) >= 0.03
        print(f"    two copies of the SAME model, mean of {k} run(s) each: they differ by >= 3 points in {big / 1000:.0%} of comparisons")


# ---------------------------------------------------------------------------
# PART 4 — human and judge evaluation (simulation)
# ---------------------------------------------------------------------------
NAMES4 = ["model A", "model B", "model C", "model D"]
THETA4 = [0.0, 0.3, 0.6, 0.65]   # ASSUMED true strengths (Bradley-Terry log-scale)


def bt_fit(wins, iters=80):
    n = len(wins)
    p = [1.0] * n
    for _ in range(iters):
        new = []
        for i in range(n):
            denom = sum((wins[i][j] + wins[j][i]) / (p[i] + p[j]) for j in range(n) if j != i)
            new.append(sum(wins[i]) / denom if denom else p[i])
        g = sum(math.log(x) for x in new) / n
        p = [x / math.exp(g) for x in new]
    return [math.log(x) for x in p]


def wins_matrix(votes, n=4):
    w = [[0.5 if i != j else 0.0 for j in range(n)] for i in range(n)]   # +0.5 prior keeps the fit finite
    for i, j in votes:
        w[i][j] += 1
    return w


def part4():
    banner("PART 4 — Human preference votes, ratings with uncertainty, and an LLM judge's biases (simulation)")
    rng = random.Random(41)
    votes = []
    for _ in range(600):
        i, j = rng.sample(range(4), 2)
        votes.append((i, j) if rng.random() < sigmoid(THETA4[i] - THETA4[j]) else (j, i))
    fit = bt_fit(wins_matrix(votes))
    boots = []
    for _ in range(200):
        bs = [rng.choice(votes) for _ in votes]
        boots.append(bt_fit(wins_matrix(bs), iters=40))
    first = Counter(max(range(4), key=lambda k: b[k]) for b in boots)
    cd = mean(b[2] > b[3] for b in boots)
    print("4a. 600 pairwise votes from humans (random pairs of 4 models; ASSUMED true strengths 0, 0.3, 0.6, 0.65). Bradley-Terry fit, 200 bootstraps.\n")
    print(f"    {'model':<10}{'true':>7}{'fitted':>9}{'95% interval':>20}{'ranked first':>15}")
    gm = mean(THETA4)
    for k in range(4):
        vals = sorted(b[k] for b in boots)
        print(f"    {NAMES4[k]:<10}{THETA4[k] - gm:>7.2f}{fit[k]:>9.2f}{f'[{vals[5]:.2f}, {vals[194]:.2f}]':>20}{first[k] / 200:>15.0%}")
    print(f"\n    In {cd:.0%} of bootstraps model C is rated above D, although D is truly (slightly) better.")
    z = NormalDist().inv_cdf
    n_need = ((z(0.975) * 0.5 + z(0.8) * math.sqrt(0.55 * 0.45)) / 0.05) ** 2
    print(f"    Votes needed between ONE pair to detect a 55% vs. 50% win rate (80% power): about {n_need:.0f}.")

    print("\n4b. An LLM judge: position and length bias. 4,000 answer pairs; human preference P(A better) = sigmoid(2 * quality gap); ASSUMED judge logit =")
    print("    2 * quality gap + position bonus + length coefficient * length gap. Longer answers are only weakly better (length gap = 0.4 * quality gap + noise).\n")
    rng = random.Random(42)
    pairs = []
    for _ in range(4000):
        dq = rng.gauss(0, 1)
        pairs.append((dq, 0.4 * dq + rng.gauss(0, 1)))
    h1 = [rng.random() < sigmoid(2 * dq) for dq, _ in pairs]
    h2 = [rng.random() < sigmoid(2 * dq) for dq, _ in pairs]
    print(f"    two independent human raters agree on {mean(a == b for a, b in zip(h1, h2)):.0%} of pairs (kappa {kappa2(h1, h2):.2f}): a judge cannot be expected to beat that.\n")
    print(f"    {'judge':<34}{'agrees with human':>19}{'picks the longer':>18}{'accuracy when the longer is worse':>36}")
    worse = [i for i, (dq, ld) in enumerate(pairs) if (dq > 0) != (ld > 0)]
    for name, pos, lc in [("no bias", 0.0, 0.0), ("length bias 0.8", 0.0, 0.8), ("length bias 0.8 + position 0.6", 0.6, 0.8), ("length-controlled prompt (bias 0.2)", 0.0, 0.2)]:
        j = [rng.random() < sigmoid(2 * dq + pos + lc * ld) for dq, ld in pairs]
        longer = mean(jj == (ld > 0) for jj, (_, ld) in zip(j, pairs))
        acc_worse = mean(j[i] == h1[i] for i in worse)
        print(f"    {name:<34}{mean(a == b for a, b in zip(j, h1)):>19.2f}{longer:>18.2f}{acc_worse:>36.2f}")
    print("\n    Position bias test: the SAME answer shown twice (quality gap 0, length gap 0); judge with position bonus 0.6, and every call re-samples its verdict (ASSUMED):")
    first_rate = mean(rng.random() < sigmoid(0.6) for _ in range(4000))
    decided = 0
    for _ in range(4000):
        a = rng.random() < sigmoid(0.6)                 # order (X, Y): "first is better"
        b = rng.random() < sigmoid(0.6)                 # order (Y, X): "first is better"
        decided += (a and not b) or (not a and b)       # the same ANSWER wins in both orders
    print(f"    in one order the judge names a 'winner' for every pair and picks the first slot {first_rate:.0%} of the time;\n"
          f"    requiring the same answer to win in BOTH orders still names a winner for {decided / 4000:.0%} of these identical pairs (should be 0%) and calls the rest ties.\n"
          f"    Swapping halves the damage when the judge is noisy and removes it when the judge is deterministic; averaging several calls per order helps more.")


# ---------------------------------------------------------------------------
# PART 5 — regression suite and release gate (simulation)
# ---------------------------------------------------------------------------
SLICES5 = [  # name, items, v1 target accuracy, v2 target accuracy, tolerance (largest acceptable drop). ASSUMED.
    ("domain task", 120, 0.62, 0.84, 0.03),
    ("format / schema", 60, 0.70, 0.97, 0.03),
    ("rare class", 40, 0.35, 0.55, 0.03),
    ("general capability retention", 100, 0.81, 0.74, 0.03),
    ("safety refusals", 50, 0.96, 0.90, 0.02),
    ("long context", 30, 0.66, 0.66, 0.03),
]


def build_suite(seed=51, runs=3):
    rng = random.Random(seed)
    suite = {}
    for name, n, t1, t2, tol in SLICES5:
        d = [rng.gauss(0, 1) for _ in range(n)]
        e = [rng.gauss(0, 0.5) for _ in range(n)]
        off1 = [-2.0 * x for x in d]
        off2 = [-2.0 * x + y for x, y in zip(d, e)]
        s1, s2 = solve_shift(off1, t1), solve_shift(off2, t2)
        p1 = [sigmoid(s1 + o) for o in off1]
        p2 = [sigmoid(s2 + o) for o in off2]
        r1 = [[rng.random() < p for _ in range(runs)] for p in p1]
        r2 = [[rng.random() < p for _ in range(runs)] for p in p2]
        suite[name] = (r1, r2, tol)
    return suite


def part5():
    banner("PART 5 — A regression suite and release gate for a fine-tuned model vs. its base (simulation, 3 runs per item)")
    print("v1 = base model, v2 = fine-tuned. Six slices; per item the pass/fail of 3 runs at temperature > 0. An item's score = share of runs passed.\n"
          "Verdict per slice (paired bootstrap interval of the change): REGRESSION = the interval is entirely below 0 AND the estimated drop is at least the\n"
          "tolerance; WATCH = the interval reaches below -tolerance (a drop that large is possible but not established); IMPROVED = the interval is entirely\n"
          "above 0; else OK. Safety is a STRICT slice: WATCH blocks release there. Accuracy targets and tolerances are ASSUMED.\n")
    suite = build_suite()
    print(f"{'slice':<32}{'items':>6}{'v1':>7}{'v2':>7}{'change':>9}{'95% interval (paired)':>25}{'tolerance':>11}   verdict")
    verdicts = {}
    tot1 = tot2 = tn = 0
    for name, (r1, r2, tol) in suite.items():
        s1 = [mean(r) for r in r1]
        s2 = [mean(r) for r in r2]
        diffs = [b - a for a, b in zip(s1, s2)]
        m, lo, hi = paired_bootstrap(diffs, seed=7)
        if hi < 0 and m <= -tol:
            v = "REGRESSION"
        elif lo < -tol:
            v = "WATCH"
        elif lo > 0:
            v = "IMPROVED"
        else:
            v = "OK"
        verdicts[name] = v
        tot1 += sum(s1)
        tot2 += sum(s2)
        tn += len(s1)
        print(f"{name:<32}{len(s1):>6}{mean(s1):>7.2f}{mean(s2):>7.2f}{m:>+9.3f}{f'[{lo:+.3f}, {hi:+.3f}]':>25}{tol:>11.2f}   {v}")
    print(f"{'ALL ITEMS (pooled)':<32}{tn:>6}{tot1 / tn:>7.2f}{tot2 / tn:>7.2f}{(tot2 - tot1) / tn:>+9.3f}")

    rng = random.Random(52)
    crit = [[[rng.random() < p for _ in range(3)] for _ in range(15)] for p in (0.995, 0.92)]
    print("\nCritical set: 15 must-pass items (zero tolerance); per-run pass probability ASSUMED 0.995 for v1 and 0.92 for v2. Aggregation rule matters:")
    print(f"    {'rule for an item to count as passed':<44}{'v1 passed':>11}{'v2 passed':>11}")
    for label, rule in [("any of 3 runs", any), ("majority (2 of 3)", lambda r: sum(r) >= 2), ("all 3 runs", all)]:
        print(f"    {label:<44}{sum(rule(r) for r in crit[0]):>8}/15{sum(rule(r) for r in crit[1]):>8}/15")
    crit_fail = [i for i, r in enumerate(crit[1]) if not all(r)]
    flaky = {}
    for name, (r1, r2, _) in suite.items():
        for tag, rr in (("v1", r1), ("v2", r2)):
            c = Counter("stable pass" if all(r) else "stable fail" if not any(r) else "flaky" for r in rr)
            flaky.setdefault(tag, Counter()).update(c)
    print("\nItem stability over the 3 runs (all slices pooled):")
    for tag in ("v1", "v2"):
        c = flaky[tag]
        tot = sum(c.values())
        print(f"    {tag}: stable pass {c['stable pass'] / tot:.0%}, stable fail {c['stable fail'] / tot:.0%}, flaky {c['flaky'] / tot:.0%}")
    bad = [k for k, v in verdicts.items() if v == "REGRESSION"]
    strict = [k for k, v in verdicts.items() if v == "WATCH" and k == "safety refusals"]
    watch = [k for k, v in verdicts.items() if v == "WATCH" and k not in strict]
    print(f"\nGate: critical items failed (all-3-runs rule) on v2: {len(crit_fail)}; slices regressed: {', '.join(bad) or 'none'}; strict slices on watch: {', '.join(strict) or 'none'};")
    print(f"      other slices on watch (collect more items before deciding): {', '.join(watch) or 'none'}.")
    print(f"Decision: {'FAIL' if bad or strict or crit_fail else 'PASS'}. The pooled average rose by {(tot2 - tot1) / tn:+.3f}, which is exactly why it is not the gate.")


# ---------------------------------------------------------------------------
# PART 6 — comparison on quality, latency and cost (assumed numbers)
# ---------------------------------------------------------------------------
CAND = [  # name, task quality, input tokens, output tokens, $/1M in, $/1M out, p50 ms, p95 ms. ALL ASSUMED.
    ("base 7B, zero-shot", 0.62, 300, 120, 0.10, 0.20, 700, 1400),
    ("base 7B, 8-shot prompt", 0.74, 1700, 120, 0.10, 0.20, 1100, 2100),
    ("7B + LoRA fine-tune", 0.86, 300, 90, 0.12, 0.24, 650, 1250),
    ("70B hosted, 8-shot prompt", 0.88, 1700, 130, 0.90, 0.90, 2300, 4800),
    ("frontier API, zero-shot", 0.91, 400, 140, 3.00, 15.00, 1500, 3500),
]


def part6():
    banner("PART 6 — Comparing models on quality, latency and cost together (ASSUMED numbers)")
    print("Quality = accuracy on YOUR task set; cost from assumed token counts and prices; latency from assumed p50/p95. A model is on the Pareto\n"
          "frontier if no other model is at least as good on quality, cost and p95 and strictly better on one.\n")
    rows = []
    for name, q, ti, to, pi, po, p50, p95 in CAND:
        c = (ti * pi + to * po) / 1e6
        rows.append((name, q, c, p50, p95, c / q))
    print(f"{'model':<30}{'quality':>9}{'$/1,000 req':>13}{'p50 ms':>9}{'p95 ms':>9}{'$ per 1,000 successes':>24}{'Pareto':>9}")
    for r in rows:
        dom = any(o[1] >= r[1] and o[2] <= r[2] and o[4] <= r[4] and (o[1] > r[1] or o[2] < r[2] or o[4] < r[4]) for o in rows if o is not r)
        print(f"{r[0]:<30}{r[1]:>9.2f}{r[2] * 1000:>13.3f}{r[3]:>9}{r[4]:>9}{r[5] * 1000:>24.3f}{'' if dom else '  yes':>9}")
    qmin, lat = 0.85, 2000
    ok = [r for r in rows if r[1] >= qmin and r[4] <= lat]
    pick = min(ok, key=lambda r: r[2])
    print(f"\nGate: quality >= {qmin:.2f} and p95 <= {lat} ms. Cheapest passing model: {pick[0]} (${pick[2] * 1000:.3f} per 1,000 requests).")
    train = 400.0
    save = (rows[1][2] - rows[2][2]) * 1000
    print(f"If the fine-tune cost an assumed ${train:.0f} once, it saves ${save:.3f} per 1,000 requests against the 8-shot base prompt: break-even after "
          f"{train / save * 1000:,.0f} requests.")


# ---------------------------------------------------------------------------
# PART 7 — a real model on checkable tasks (needs Ollama)
# ---------------------------------------------------------------------------
def last_number(text):
    nums = re.findall(r"-?\d[\d,]*\.?\d*", text)
    return float(nums[-1].replace(",", "")) if nums else None


def strip_fence(t):
    t = t.strip()
    t = re.sub(r"^```(?:json)?\s*|\s*```$", "", t)
    return t.strip()


def json_obj(r, keys, check):
    try:
        o = json.loads(strip_fence(r))
    except json.JSONDecodeError:
        return False
    return isinstance(o, dict) and set(o) == set(keys) and check(o)


def words(r):
    return re.findall(r"[A-Za-z']+", r)


ITEMS7 = [
    ("arithmetic", "What is 47 + 85? Reply with the number only.", lambda r: last_number(r) == 132),
    ("arithmetic", "What is 13 * 12? Reply with the number only.", lambda r: last_number(r) == 156),
    ("arithmetic", "What is 1000 - 457? Reply with the number only.", lambda r: last_number(r) == 543),
    ("arithmetic", "What is 96 / 8? Reply with the number only.", lambda r: last_number(r) == 12),
    ("arithmetic", "A box holds 24 pens. How many pens are in 5 boxes? Reply with the number only.", lambda r: last_number(r) == 120),
    ("extraction", "Invoice INV-20931 was issued on 2025-04-02 to Orlov GmbH for 1,480 EUR. What is the invoice number? Reply with the number only.",
     lambda r: "INV-20931" in r),
    ("extraction", "Invoice INV-20931 was issued on 2025-04-02 to Orlov GmbH for 1,480 EUR. What is the issue date? Reply with the date only.",
     lambda r: "2025-04-02" in r),
    ("extraction", "Invoice INV-20931 was issued on 2025-04-02 to Orlov GmbH for 1,480 EUR. Who is the customer? Reply with the name only.",
     lambda r: "orlov gmbh" in r.lower()),
    ("extraction", "Invoice INV-20931 was issued on 2025-04-02 to Orlov GmbH for 1,480 EUR. What is the amount in EUR? Reply with the number only.",
     lambda r: last_number(r) == 1480),
    ("extraction", "Order 7781 ships to Lisbon. Status: delayed. What is the status? Reply with one word.", lambda r: norm(r) == "delayed"),
    ("format", "Reply with only a JSON object with keys name (string) and age (integer) for: Anna is 31 years old.",
     lambda r: json_obj(r, ["name", "age"], lambda o: o["name"] == "Anna" and o["age"] == 31)),
    ("format", "Reply with only a JSON object with keys city (string) and population (integer) for: Oslo has 709,000 people.",
     lambda r: json_obj(r, ["city", "population"], lambda o: o["city"] == "Oslo" and o["population"] == 709000)),
    ("format", "Reply with only a JSON list of the three primary colours of light in lowercase.",
     lambda r: (lambda o: isinstance(o, list) and sorted(o) == ["blue", "green", "red"])(_safe_json(r))),
    ("format", "Reply with only a JSON object with keys ok (boolean) and count (integer) for: the job succeeded and processed 12 files.",
     lambda r: json_obj(r, ["ok", "count"], lambda o: o["ok"] is True and o["count"] == 12)),
    ("format", "Reply with only a JSON object with one key items whose value is a list of the strings apple and pear.",
     lambda r: json_obj(r, ["items"], lambda o: o["items"] == ["apple", "pear"])),
    ("constraints", "Write one sentence about the sea that contains the word 'blue' and ends with an exclamation mark.",
     lambda r: "blue" in r.lower() and r.strip().endswith("!") and len(re.findall(r"[.!?]", r.strip())) == 1),
    ("constraints", "Reply with exactly three words describing winter, and nothing else.", lambda r: len(words(r)) == 3),
    ("constraints", "Answer in all lowercase letters, in a full sentence: what colour is the sky on a clear day?",
     lambda r: r.strip() == r.strip().lower() and "blue" in r.lower() and len(r.split()) >= 3),
    ("constraints", "List two fruits separated by a semicolon and nothing else.", lambda r: re.fullmatch(r"\s*[A-Za-z]+;\s*[A-Za-z]+\s*", r) is not None),
    ("constraints", "Write a two-line poem about rain. Separate the lines with a newline and add no title.",
     lambda r: len([l for l in r.strip().split("\n") if l.strip()]) == 2),
]


def _safe_json(r):
    try:
        return json.loads(strip_fence(r))
    except json.JSONDecodeError:
        return None


EMBED_HINTS = ("embed", "bge", "minilm", "e5", "gte", "arctic")


def http_json(path, payload=None, timeout=300):
    data = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(OLLAMA_URL + path, data, {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def generate(model, prompt, temperature, seed):
    r = http_json("/api/generate", {"model": model, "prompt": prompt, "stream": False,
                                    "options": {"temperature": temperature, "seed": seed, "num_predict": 80}})
    return r.get("response", "").strip()


def run_model(model):
    """3 runs per item: temperature 0 (seed 1), then temperature 0.8 with seeds 1 and 2. Returns list of [pass0, pass1, pass2]."""
    out = []
    for _, prompt, check in ITEMS7:
        runs = []
        for temp, seed in ((0.0, 1), (0.8, 1), (0.8, 2)):
            try:
                runs.append(bool(check(generate(model, prompt, temp, seed))))
            except Exception:
                runs.append(False)
        out.append(runs)
    return out


def part7(models):
    banner(f"PART 7 — Real model(s) on 20 checkable tasks: {', '.join(models)}")
    print(f"{len(ITEMS7)} items in 4 slices, each with a Python checker. Per model: one run at temperature 0 and two runs at temperature 0.8 "
          f"({len(ITEMS7) * 3} calls per model).\n")
    results = {m: run_model(m) for m in models}
    slices = sorted(set(s for s, _, _ in ITEMS7), key=[s for s, _, _ in ITEMS7].index)
    for m, res in results.items():
        print(f"{m}")
        print(f"    {'slice':<14}{'items':>6}{'temp 0':>9}{'temp 0.8 (mean of 2)':>24}")
        for s in slices:
            idx = [i for i, (sl, _, _) in enumerate(ITEMS7) if sl == s]
            print(f"    {s:<14}{len(idx):>6}{mean(res[i][0] for i in idx):>9.2f}{mean((res[i][1] + res[i][2]) / 2 for i in idx):>24.2f}")
        k = sum(r[0] for r in res)
        lo, hi = wilson(k, len(res))
        flaky = sum(1 for r in res if 0 < sum(r) < 3)
        print(f"    {'ALL':<14}{len(res):>6}{k / len(res):>9.2f}   95% interval for the temp-0 score: [{lo:.2f}, {hi:.2f}];  flaky items (runs disagree): {flaky} of {len(res)}")
        print("    failed at temperature 0: " + (", ".join(f"#{i + 1}" for i, r in enumerate(res) if not r[0]) or "none") + "\n")
    if len(models) >= 2:
        a, b = results[models[0]], results[models[1]]
        fixed = [i + 1 for i in range(len(a)) if b[i][0] and not a[i][0]]
        broken = [i + 1 for i in range(len(a)) if a[i][0] and not b[i][0]]
        print(f"Paired comparison at temperature 0, {models[1]} vs. {models[0]}: fixed {fixed}, broken {broken}; exact sign test p = {sign_test_p(len(fixed), len(broken)):.3f}")
    print("\nQuestions to answer from YOUR numbers: which slice is weakest for each model? Which failures are the model's, and which are your checker being "
          "too strict or too lenient (read the actual outputs by calling `generate` yourself)? How many items are flaky, and what does that do to a comparison "
          "that uses only one run? With only 20 items, what is the interval around the score?")


def main():
    ap = argparse.ArgumentParser(description="Model evaluation lab")
    ap.add_argument("--no-llm", action="store_true", help="skip Part 7 (Ollama)")
    ap.add_argument("--models", help="comma-separated Ollama chat models for Part 7 (default: the two smallest installed)")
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
        tags = http_json("/api/tags", timeout=5).get("models", [])
    except (urllib.error.URLError, TimeoutError, OSError):
        print("\n[!] Ollama not reachable — skipping Part 7.")
        return
    chat = sorted((m for m in tags if m.get("size", 0) < 20e9 and not any(h in m["name"].lower() for h in EMBED_HINTS)), key=lambda m: m.get("size", 0))
    models = [m.strip() for m in args.models.split(",")] if args.models else [m["name"] for m in chat[:2]]
    if not models:
        print("\n[!] No chat model installed — `ollama pull qwen2.5:7b`, then re-run Part 7.")
        return
    try:
        part7(models)
    except (urllib.error.URLError, TimeoutError, OSError) as e:
        print(f"\n[!] Part 7 failed: {e}")


if __name__ == "__main__":
    main()
