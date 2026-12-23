#!/usr/bin/env python3
"""
Lab W5-D1: When to fine-tune — the decision framework
=====================================================

OBJECTIVE
---------
Fine-tuning is one of five levers (prompting, retrieval, tools/agents, fine-tuning, a different model). It is the
slowest and most expensive to change, so it comes after you have diagnosed WHAT is wrong. Practise the diagnosis,
see where more training data beats what fits in a prompt, see why facts do not belong in weights, and cost the
decision.

  Part 1  Decision procedure     diagnose the gap, then pick the lever: 12 scenarios
  Part 2  Examples vs. context   learning curves: examples in a prompt vs. all examples used for training (toy)
  Part 3  Facts in weights       knowledge learned in training vs. retrieved, and what an update costs (simulation)
  Part 4  Cost break-even        one-off and running costs of prompt-only vs. fine-tuned small model
  Part 5  (Ollama, optional)     real few-shot scaling: accuracy, prompt tokens and latency vs. number of examples

WHAT YOU SHOULD LEARN
---------------------
* Diagnose first: missing KNOWLEDGE (retrieval), wrong BEHAVIOUR (format, style, policy), missing SKILL, missing ACTIONS
  (tools), or COST/LATENCY pressure each point at a different lever.
* Prompting is the baseline and the cheapest experiment; measure it on a golden set before anything else.
* Fine-tuning changes behaviour and skill; it is a poor way to store changing, citable or permissioned facts.
* The structural advantage of training is volume: it can use far more examples than fit in a context window, and it
  removes long prompts from every call. Retrieved ('dynamic') examples close part of that gap.
* Training compute is often the small cost; labelled data, evaluation and maintenance dominate.

HONESTY NOTE
------------
Parts 2, 3 and 4 are TOY MODELS. Part 2 uses a bag-of-words classifier and a nearest-neighbour matcher as stand-ins
for 'training' and 'in-context learning' on synthetic data: it shows the shape of the argument, not how an LLM behaves.
Part 3 is a SIMULATION with learning and retrieval probabilities I chose. Part 4 uses PLACEHOLDER prices and effort
estimates. The decision rules in Part 1 encode this lesson's framework (my judgement), they are not an industry
standard or a measured result. Part 5 uses a real model; I tested only its plumbing with an in-process stand-in.

USAGE
-----
    python3 finetune_decision_lab.py --no-llm
    python3 finetune_decision_lab.py                    # + Part 5 (smallest installed chat model)
    python3 finetune_decision_lab.py --gen-model qwen2.5:7b
"""

import argparse
import json
import math
import os
import random
import time
import urllib.error
import urllib.request
from collections import Counter, defaultdict

OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://localhost:11434")


def banner(t):
    print("\n" + "=" * 78 + f"\n{t}\n" + "=" * 78)


# ---------------------------------------------------------------------------
# PART 1 — decision procedure
# ---------------------------------------------------------------------------
def decide(s):
    """Returns (levers, reasons). Encodes the lesson's framework; the order of the checks matters."""
    r = []
    if s["prompt_acc"] is None:
        return ["measure first"], ["No golden set or baseline: write one and test the best prompt before choosing anything."]
    if s["prompt_acc"] >= s["target"]:
        return ["prompt (+ evaluation)"], [f"Baseline {s['prompt_acc']:.2f} already meets the target {s['target']:.2f}; keep it and monitor."]
    gap, n = s["gap"], s["labeled"]
    levers = []
    if gap == "knowledge":
        levers.append("RAG")
        r.append("The model lacks facts (private, changing, or needing citations/permissions): retrieval, not weights.")
        if s["acl"]:
            r.append("Per-user permissions are enforced at retrieval time; weights cannot enforce them.")
    elif gap == "action":
        levers.append("tools / agent")
        r.append("The task needs to look things up or act in other systems: tool calling and a workflow.")
    elif gap == "behaviour":
        r.append("Format, style or policy is inconsistent: try instructions, few-shot examples and structured outputs first.")
        if s["format_fixable"]:
            levers.append("structured outputs / constrained decoding")
            r.append("A schema or grammar can enforce the format without training.")
        if n >= 500:
            levers.append("fine-tuning (SFT)")
            r.append(f"{n} labelled examples are enough to try SFT if prompting plateaus below the target.")
        else:
            levers.append("prompt + few-shot (collect more examples)")
            r.append(f"Only {n} labelled examples: not enough for a reliable fine-tune yet; collect and curate more.")
    elif gap == "skill":
        levers.append("stronger model / prompting techniques")
        r.append("The task itself is hard for the model (rare language, domain classification): first try a stronger model.")
        if n >= 1000:
            levers.append("fine-tuning (SFT / classifier)")
            r.append(f"{n} labelled examples support fine-tuning for the domain skill.")
        else:
            r.append(f"With {n} labelled examples fine-tuning is premature; label more.")
    elif gap == "cost":
        if s["volume"] >= 100_000 and n >= 1000:
            levers.append("distil / fine-tune a small model")
            r.append(f"{s['volume']:,} calls/day and {n} labelled examples: a small tuned model removes the long prompt and the large-model price.")
        else:
            levers.append("smaller model + caching + shorter prompt")
            r.append("Volume or data is too small to justify training: reduce tokens, route, cache first.")
    if s["gap"] == "mixed":
        levers += ["RAG", "fine-tuning (style only) later"]
        r.append("Facts and style are both off: retrieval for the facts; tune style only after the facts are fixed.")
    if s["facts_change"] and "fine-tuning" in " ".join(levers):
        r.append("Warning: do not teach changing facts through training; combine with retrieval.")
    return levers, r


SCENARIOS = [
    ("1  HR policy Q&A; policies change monthly", dict(prompt_acc=0.62, target=0.90, gap="knowledge", labeled=0, acl=True, facts_change=True, volume=5_000, format_fixable=False)),
    ("2  Brand voice for support replies", dict(prompt_acc=0.70, target=0.90, gap="behaviour", labeled=3000, acl=False, facts_change=False, volume=20_000, format_fixable=False)),
    ("3  Invoice fields as strict JSON (200 examples)", dict(prompt_acc=0.93, target=0.99, gap="behaviour", labeled=200, acl=False, facts_change=False, volume=50_000, format_fixable=True)),
    ("4  400-class medical coding", dict(prompt_acc=0.55, target=0.85, gap="skill", labeled=20000, acl=False, facts_change=False, volume=30_000, format_fixable=False)),
    ("5  Book travel across three APIs", dict(prompt_acc=0.40, target=0.90, gap="action", labeled=0, acl=False, facts_change=False, volume=2_000, format_fixable=False)),
    ("6  Meeting summaries already good", dict(prompt_acc=0.91, target=0.90, gap="behaviour", labeled=5000, acl=False, facts_change=False, volume=1_000, format_fixable=False)),
    ("7  Intent routing, 2M calls/day, accuracy fine", dict(prompt_acc=0.80, target=0.93, gap="cost", labeled=15000, acl=False, facts_change=False, volume=2_000_000, format_fixable=False)),
    ("8  Customer FAQ bot, nothing measured", dict(prompt_acc=None, target=0.90, gap="knowledge", labeled=0, acl=False, facts_change=True, volume=10_000, format_fixable=False)),
    ("9  Legal Q&A over private contracts with citations", dict(prompt_acc=0.50, target=0.90, gap="knowledge", labeled=0, acl=True, facts_change=True, volume=1_000, format_fixable=False)),
    ("10 Code generation in an internal DSL (5k examples)", dict(prompt_acc=0.40, target=0.80, gap="skill", labeled=5000, acl=False, facts_change=False, volume=3_000, format_fixable=False)),
    ("11 Policy-compliant tone, 300 examples", dict(prompt_acc=0.85, target=0.95, gap="behaviour", labeled=300, acl=False, facts_change=False, volume=40_000, format_fixable=False)),
    ("12 Support bot: wrong facts AND off-brand tone", dict(prompt_acc=0.55, target=0.90, gap="mixed", labeled=2000, acl=False, facts_change=True, volume=25_000, format_fixable=False)),
]


def part1():
    banner("PART 1 — Diagnose the gap, then pick the lever (12 scenarios; the rules encode this lesson's framework)")
    for name, s in SCENARIOS:
        levers, reasons = decide(s)
        print(f"{name}\n    prompt baseline {s['prompt_acc']} target {s['target']} gap={s['gap']} labelled={s['labeled']}"
              f" volume/day={s['volume']:,}\n    -> {' + '.join(levers)}")
        for x in reasons[:2]:
            print(f"       - {x}")
    print("\nThe inputs that matter most are the measured baseline and the gap type; the rest decides between the options.")
    print("The gap type itself comes from READING FAILURES: wrong or missing facts -> knowledge; right facts in the wrong form ->")
    print("behaviour; wrong answer from correct context -> skill or reasoning; cannot reach the data or act -> tools; fine but too")
    print("slow or expensive -> cost. Misdiagnosis is the usual reason a fine-tuning project fails.")


# ---------------------------------------------------------------------------
# PART 2 — examples in the prompt vs. examples used for training (toy)
# ---------------------------------------------------------------------------
INTENTS = 8
SIG = {i: [f"s{i}_{j}" for j in range(6)] for i in range(INTENTS)}      # signature words per intent
FILLER = [f"f{j}" for j in range(40)]


def make_example(rng, intent, confusion=0.30):
    words = []
    for _ in range(3):
        src = intent if rng.random() > confusion else rng.randrange(INTENTS)    # some words come from another intent
        words.append(rng.choice(SIG[src]))
    words += rng.sample(FILLER, 4)
    return words, intent


def make_data(rng, n):
    return [make_example(rng, rng.randrange(INTENTS)) for _ in range(n)]


def jaccard(a, b):
    a, b = set(a), set(b)
    return len(a & b) / len(a | b)


def predict_knn(pool, words, k):
    best = sorted(pool, key=lambda ex: -jaccard(ex[0], words))[:k]
    votes = Counter(l for _, l in best)
    return votes.most_common(1)[0][0]


class NB:
    """Multinomial naive Bayes: the 'trained' stand-in that can use every example."""

    def __init__(self, data):
        self.c = defaultdict(Counter)
        self.n = Counter()
        for w, l in data:
            self.n[l] += 1
            self.c[l].update(w)
        self.V = len({x for c in self.c.values() for x in c})

    def predict(self, words):
        tot = sum(self.n.values())
        best, bl = -1e18, 0
        for l in range(INTENTS):
            tc = sum(self.c[l].values())
            s = math.log((self.n[l] + 1) / (tot + INTENTS))
            for w in words:
                s += math.log((self.c[l][w] + 1) / (tc + self.V + 1))
            if s > best:
                best, bl = s, l
        return bl


def part2():
    banner("PART 2 — Examples in the prompt vs. examples used for training (TOY: synthetic intents, NB and kNN stand-ins)")
    print("8 intents; each utterance has 3 signature words, each of which comes from ANOTHER intent 30% of the time (so 100% is out of reach), plus 4 filler words.")
    print("  static few-shot   : 32 random examples fit in the 'prompt'; the matcher uses only those")
    print("  dynamic few-shot  : the k = min(16, n/4) examples most similar to the query are selected from ALL n labelled examples")
    print("  trained           : naive Bayes trained on all n examples (stand-in for fine-tuning)")
    print("  trained, 10% noisy labels : the same with 10% of labels wrong\n")
    sizes = [8, 16, 32, 64, 128, 256, 512, 1024, 2048]
    print(f"{'labelled n':>10}{'static few-shot':>17}{'dynamic few-shot':>18}{'trained':>9}{'trained, noisy':>16}")
    for n in sizes:
        acc = defaultdict(list)
        for seed in range(6):
            rng = random.Random(100 + seed)
            data = make_data(rng, n)
            test = make_data(random.Random(900 + seed), 400)
            static = rng.sample(data, min(32, n))
            noisy = [(w, l if rng.random() > 0.10 else rng.randrange(INTENTS)) for w, l in data]
            nb, nbn = NB(data), NB(noisy)
            acc["static"].append(sum(predict_knn(static, w, 3) == l for w, l in test) / len(test))
            acc["dynamic"].append(sum(predict_knn(data, w, min(16, max(1, n // 4))) == l for w, l in test) / len(test))
            acc["nb"].append(sum(nb.predict(w) == l for w, l in test) / len(test))
            acc["nbn"].append(sum(nbn.predict(w) == l for w, l in test) / len(test))
        m = {k: sum(v) / len(v) for k, v in acc.items()}
        print(f"{n:>10}{m['static']:>17.2f}{m['dynamic']:>18.2f}{m['nb']:>9.2f}{m['nbn']:>16.2f}")
    print("\nAverages over 6 random datasets, 400 test utterances each. Reading it: with few examples every method is limited by data;")
    print("past what fits in the prompt, static few-shot stops improving while training keeps using every example; selecting")
    print("similar examples per query (dynamic few-shot, i.e. retrieval over examples) recovers part of the gap without training;")
    print("noisy labels cost a few points for the trained model at moderate n (differences of one point are noise), which is why data quality")
    print("(Day 4) matters as much as quantity.")
    print("An LLM also brings prior knowledge, so its few-shot curve starts much higher; the point here is only the structure.")


# ---------------------------------------------------------------------------
# PART 3 — facts in weights vs. retrieval (simulation)
# ---------------------------------------------------------------------------
def part3():
    banner("PART 3 — Facts in weights vs. retrieved facts (SIMULATION with assumed probabilities)")
    rng = random.Random(8)
    F, CHANGED = 300, 60
    p_learn = 0.35          # chance a fact is absorbed in one pass over its training example (assumption)
    p_guess = 0.05          # chance a wrong 'plausible' value is correct by luck
    p_ret, p_use = 0.90, 0.95   # retrieval finds the fact; the generator then uses it correctly (assumptions)
    print(f"{F} facts; {CHANGED} change after training. Assumptions: a fact is learned with probability 1-(1-{p_learn})^r after r training")
    print(f"repetitions; unlearned facts are answered with a plausible guess (correct {p_guess:.0%}); retrieval finds a fact {p_ret:.0%} of the")
    print(f"time and the generator then uses it correctly {p_use:.0%}. Index sync lag is 1 hour.\n")

    def ft_accuracy(r, changed_stale):
        correct = 0
        for f in range(F):
            learned = rng.random() < 1 - (1 - p_learn) ** r
            is_changed = f < CHANGED
            if is_changed and changed_stale:
                correct += 0                      # the model still states the OLD value
            else:
                correct += learned or rng.random() < p_guess
        return correct / F

    def rag_accuracy(sync_done):
        correct = 0
        for f in range(F):
            if f < CHANGED and not sync_done:
                continue
            correct += (rng.random() < p_ret and rng.random() < p_use) or rng.random() < p_guess
        return correct / F

    print(f"{'approach':<42}{'before the change':>19}{'after, before retraining':>26}")
    for r in (1, 3, 10):
        a = sum(ft_accuracy(r, False) for _ in range(40)) / 40
        b = sum(ft_accuracy(r, True) for _ in range(40)) / 40
        print(f"{f'fine-tuned on the facts, {r}x repetitions':<42}{a:>19.2f}{b:>26.2f}")
    a = sum(rag_accuracy(True) for _ in range(40)) / 40
    print(f"{'retrieval (index synced after 1 hour)':<42}{a:>19.2f}{a:>26.2f}")
    print("\nThe fine-tuned model needs many repetitions to absorb facts and then states the OLD value for every changed fact until the")
    print("next training run (a new run per change set, plus evaluation). Retrieval updates with the next sync, can show the source,")
    print("and can respect permissions. Fine-tuning is the right tool for HOW to answer (format, tone, policy, skill), retrieval for WHAT is true.")
    print("Research also reports that facts learned in one direction ('A is B') are not reliably recalled in the other ('B is A').")


# ---------------------------------------------------------------------------
# PART 4 — cost break-even (placeholder numbers)
# ---------------------------------------------------------------------------
def part4():
    banner("PART 4 — Cost break-even: long prompt on a large model vs. fine-tuned small model (PLACEHOLDER numbers)")
    big_in, big_out = 3.00, 15.00         # $ per 1M tokens, large hosted model (assumed)
    small_in, small_out = 0.45, 1.80      # $ per 1M tokens, fine-tuned small model (assumed)
    prompt_a = 1800 + 100                 # instructions + 12 examples + the user input
    prompt_b = 150 + 100
    out_tok = 60
    cost_a = (prompt_a * big_in + out_tok * big_out) / 1e6
    cost_b = (prompt_b * small_in + out_tok * small_out) / 1e6
    print(f"Per call: prompt-only on the large model {prompt_a}+{out_tok} tokens = ${cost_a:.5f};  fine-tuned small model {prompt_b}+{out_tok} = ${cost_b:.5f}\n")
    n_ex, tok_ex, epochs, train_price = 5000, 400, 3, 8.0
    train = n_ex * tok_ex * epochs / 1e6 * train_price
    label = n_ex * 2 / 60 * 30            # 2 minutes per example at $30/h
    eng = 80 * 100                        # engineering and evaluation hours at $100/h
    retrains = 4
    retrain = train + 10 * 100            # compute + 10 hours of evaluation
    one_off = train + label + eng
    yearly_fixed = one_off + retrains * retrain
    print("One-off: training compute ${:,.0f} ({} examples x {} tokens x {} epochs at ${}/1M) + labelling ${:,.0f} + engineering/evaluation ${:,.0f} = ${:,.0f}".format(
        train, n_ex, tok_ex, epochs, train_price, label, eng, one_off))
    print(f"Running: {retrains} retrains a year at ${retrain:,.0f} each (compute + evaluation). First-year fixed cost ${yearly_fixed:,.0f}.")
    print(f"Note which line dominates: compute is ${train:,.0f}; labelling and people are ${label + eng:,.0f}.\n")
    print(f"{'calls/day':>11}{'prompt-only $/yr':>18}{'fine-tuned $/yr':>17}{'cheaper':>12}")
    for v in (1_000, 10_000, 100_000, 1_000_000, 10_000_000):
        a = v * 365 * cost_a
        b = v * 365 * cost_b + yearly_fixed
        print(f"{v:>11,}{a:>18,.0f}{b:>17,.0f}{('fine-tuned' if b < a else 'prompt-only'):>12}")
    be = yearly_fixed / (365 * (cost_a - cost_b))
    print(f"\nBreak-even at about {be:,.0f} calls per day (first year, these placeholder numbers).")
    print("Not in the money column: quality (does the small tuned model reach the target?), latency (a 1,900-token prompt is slower than a")
    print("250-token one), prompt caching of the shared prefix (reduces the prompt-only cost), maintenance when requirements change, and")
    print("the option to get most of the savings by trimming the prompt or routing easy calls to a small model WITHOUT training.")


# ---------------------------------------------------------------------------
# PART 5 — real few-shot scaling (Ollama)
# ---------------------------------------------------------------------------
LABELS = ["billing", "cancel", "password", "shipping", "bug", "feature"]
POOL = {
    "billing": ["I was charged twice this month", "Why is my invoice higher than last time", "Please send me a receipt for my payment",
                "My card was declined but I still got billed", "How do I update my credit card", "There is a wrong charge on my statement",
                "Can I get a refund for the annual fee", "What is this extra fee on my bill"],
    "cancel": ["I want to cancel my subscription", "How do I close my account", "Please stop my membership at the end of the month",
               "I no longer need the service, how do I leave", "Cancel my plan effective today", "I would like to terminate my contract",
               "Turn off auto renewal for me", "Delete my account and stop billing"],
    "password": ["I forgot my password", "The reset link does not work", "I cannot log in to my account",
                 "How do I change my password", "My login keeps saying invalid credentials", "I am locked out after too many attempts",
                 "The two factor code never arrives", "Reset my sign in details please"],
    "shipping": ["Where is my package", "My order has not arrived yet", "Can I change the delivery address",
                 "The tracking number shows no updates", "How long does shipping take to Canada", "My parcel was delivered to the wrong house",
                 "When will my order ship", "The courier says delivered but I have nothing"],
    "bug": ["The app crashes when I open settings", "The export button does nothing", "I get an error 500 on the dashboard",
            "Uploads fail with a timeout", "The page shows a blank screen after login", "Search returns the wrong results",
            "The mobile app freezes on the home screen", "Notifications are not showing up"],
    "feature": ["Please add a dark mode", "It would be great to export to Excel", "Can you support single sign on in the future",
                "I wish there was a calendar view", "Add keyboard shortcuts please", "Could you integrate with Slack",
                "Would you consider a bulk edit option", "A tagging feature would help me a lot"],
}
TEST = [
    ("I got billed two times for the same order", "billing"), ("Why did the price on my invoice change", "billing"),
    ("Stop my subscription from renewing", "cancel"), ("I want out, how do I end my membership", "cancel"),
    ("I cannot sign in, I think my password is wrong", "password"), ("The code for two step login is not sent", "password"),
    ("My package still has not shown up", "shipping"), ("Can you ship this to a different address", "shipping"),
    ("The tracking page says delivered but it is not here", "shipping"), ("The app closes by itself when I tap reports", "bug"),
    ("I see an error message when saving a document", "bug"), ("The upload spinner never finishes", "bug"),
    ("It would help if you added an offline mode", "feature"), ("Please let me export my data to CSV", "feature"),
    ("Do you plan to add a Teams integration", "feature"), ("Refund me for the fee I did not agree to", "billing"),
    ("Please close my account", "cancel"), ("Reset link expired, need a new one", "password"),
    ("Where is my refund payment", "billing"), ("Delivery is late, any update", "shipping"),
    ("Buttons are misaligned and the page crashes", "bug"), ("I suggest adding a dark theme option", "feature"),
    ("How can I stop being charged", "cancel"), ("I lost access to my account", "password"),
]


def http_json(path, payload=None, timeout=300):
    data = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(OLLAMA_URL + path, data, {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


EMBED_HINTS = ("embed", "bge", "minilm", "e5", "gte", "arctic")
SCHEMA = {"type": "object", "required": ["label"], "additionalProperties": False, "properties": {"label": {"enum": LABELS}}}


def build_prompt(text, shots):
    ex = []
    per = max(1, shots // len(LABELS)) if shots else 0
    for lab in LABELS:
        ex += [(u, lab) for u in POOL[lab][:per]]
    random.Random(1).shuffle(ex)
    head = ("Classify the customer message into exactly one label: " + ", ".join(LABELS) + ". "
            'Reply as JSON {"label": ...}.\n')
    if ex:
        head += "\nExamples:\n" + "\n".join(f"Message: {u}\nLabel: {l}" for u, l in ex) + "\n"
    return head + f"\nMessage: {text}\nLabel:"


def part5(model):
    banner(f"PART 5 — Few-shot scaling with a real model ('{model}'): accuracy, prompt tokens, latency")
    print(f"{len(TEST)} test messages, {len(LABELS)} labels; examples per label in the prompt: 0, 1, 3, 6 (so 0, 6, 18, 36 examples).\n")
    print(f"{'examples/label':>15}{'accuracy':>10}{'prompt tokens':>15}{'mean s/call':>13}")
    for per in (0, 1, 3, 6):
        ok, ptok, secs = 0, 0, 0.0
        for text, gold in TEST:
            t0 = time.time()
            r = http_json("/api/generate", {"model": model, "prompt": build_prompt(text, per * len(LABELS)), "stream": False,
                                            "format": SCHEMA, "options": {"temperature": 0, "num_predict": 20}})
            secs += time.time() - t0
            ptok += int(r.get("prompt_eval_count", 0) or 0)
            try:
                ok += json.loads(r.get("response", "")).get("label") == gold
            except (json.JSONDecodeError, AttributeError):
                pass
        print(f"{per:>15}{ok / len(TEST):>10.2f}{ptok / len(TEST):>15.0f}{secs / len(TEST):>13.2f}")
    print("\nQuestions to answer from YOUR numbers: where does accuracy stop improving? How much does each extra example cost in prompt")
    print("tokens and seconds, on every call? Which test messages fail even with many examples (read them: ambiguous label, or a")
    print("real model limit)? If a fine-tuned small model matched the best row, how many calls per day would repay the effort (Part 4)?")


def main():
    ap = argparse.ArgumentParser(description="Fine-tuning decision lab")
    ap.add_argument("--no-llm", action="store_true", help="skip Part 5 (Ollama)")
    ap.add_argument("--gen-model", help="Ollama chat model for Part 5")
    args = ap.parse_args()
    part1()
    part2()
    part3()
    part4()
    if args.no_llm:
        return
    try:
        models = http_json("/api/tags", timeout=5).get("models", [])
    except (urllib.error.URLError, TimeoutError, OSError):
        print("\n[!] Ollama not reachable — skipping Part 5.")
        return
    chat = sorted((m for m in models if m.get("size", 0) < 20e9 and not any(h in m["name"].lower() for h in EMBED_HINTS)),
                  key=lambda m: m.get("size", 0))
    model = args.gen_model or (chat[0]["name"] if chat else None)
    if not model:
        print("\n[!] No chat model installed — `ollama pull qwen2.5:7b`, then re-run Part 5.")
        return
    try:
        part5(model)
    except (urllib.error.URLError, TimeoutError, OSError) as e:
        print(f"\n[!] Part 5 failed: {e}")


if __name__ == "__main__":
    main()
