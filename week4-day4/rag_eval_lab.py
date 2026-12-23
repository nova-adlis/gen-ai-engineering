#!/usr/bin/env python3
"""
Lab W4-D4: RAG evaluation
=========================

OBJECTIVE
---------
A RAG system can fail in the retriever, in the generator, or in both, and one "accuracy" number cannot tell you
which. Build a small evaluation harness, measure retrieval and generation SEPARATELY, learn how far to trust the
numbers, check an automatic judge against human labels, and turn a report into the next fix.

  Part 1  Retrieval metrics    hit@k, recall, precision, context precision, nDCG, claim-level context recall
  Part 2  Generation metrics   faithfulness, answer relevance, completeness, correctness, abstention
  Part 3  Trusting the numbers confidence intervals, minimum detectable effect, paired bootstrap
  Part 4  Report -> fix        diagnosis by failure type, oracle ablation, four fixes, dev vs held-out
  Part 5  Judge vs humans      a cheap automatic judge against 36 hand-labelled answers: agreement, kappa
  Part 6  Judge biases         position and length bias: how to MEASURE them and what swapping does (SIMULATION)
  Part 7  (Ollama, optional)   a real LLM as faithfulness judge and as pairwise judge

WHAT YOU SHOULD LEARN
---------------------
* Evaluate retrieval and generation separately, then together. The same wrong answer has different fixes.
* Faithfulness (is the answer supported by the context?) is NOT correctness (is it true / does it match the
  reference?). A faithful answer can be wrong (stale or conflicting context); an unfaithful one can be right.
* Gold labels by chunk id punish a correct but different chunk (duplicates); claim-level labels do not.
* A 30-question golden set is a smoke test: one question is 3.3 points. Report intervals and compare paired.
* An automatic judge is a measuring instrument. Calibrate it on human labels; report agreement beyond chance
  (kappa), not raw agreement, and test its position and length biases.
* Every fix that you tune on the failing questions must be checked on questions you did not look at.

HONESTY NOTE
------------
The knowledge base (26 chunks) and the 30 questions are SYNTHETIC and tiny. The five 'generators' are
DETERMINISTIC STAND-INS that mimic typical behaviours (faithful extraction, embellishing, answering from memory,
padding, being cautious); they are not language models. Faithfulness, relevance and completeness are computed by
simple LEXICAL checks (a stand-in for LLM judges); Part 5 shows where such checks fail. Part 6 is a SIMULATION
with bias parameters that I chose; it demonstrates the measurement procedure, not any real model's bias. The
numbers are therefore not benchmarks. Part 7 is the only part that uses a real model; I tested only its plumbing
against a fake server.

USAGE
-----
    python3 rag_eval_lab.py --no-llm
    python3 rag_eval_lab.py                          # + Part 7 (smallest installed chat model)
    python3 rag_eval_lab.py --judge-model qwen2.5:7b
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
from collections import Counter, defaultdict

OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://localhost:11434")

# ---------------------------------------------------------------------------
# Knowledge base (synthetic). SUPERSEDED chunks are old versions kept in the index on purpose.
# DUP lists chunks that state the same fact (a near-duplicate FAQ entry).
# ---------------------------------------------------------------------------
CHUNKS = {
    "c01": "Annual plans can be refunded within 30 days of purchase. After 30 days, refunds are pro rata for unused full months.",
    "c02": "Approved refunds are returned to the original payment method within 10 business days.",
    "c03": "As of January 2024, the Pro plan costs 14 dollars per user per month, billed annually.",
    "c04": "The Pro plan costs 12 dollars per user per month.",
    "c05": "Each Pro user receives 2 TB of storage. Extra storage costs 5 dollars per 100 GB per month.",
    "c06": "Deleted files stay in the trash for 30 days and can be restored by the owner.",
    "c07": "The last 100 versions of each file are kept for 180 days.",
    "c08": "Two-factor authentication supports authenticator apps and hardware security keys. SMS codes are not supported.",
    "c09": "After 5 failed sign-in attempts an account is locked for 15 minutes.",
    "c10": "Password reset links expire after 1 hour and can be used once.",
    "c11": "Single sign-on uses SAML 2.0 and is available on the Enterprise plan only.",
    "c12": "SCIM provisioning automatically disables a user's account within 5 minutes of removal from the directory.",
    "c13": "The API allows 600 requests per minute per token. Exceeding the limit returns HTTP 429.",
    "c14": "Clients should retry 429 responses with exponential backoff starting at 1 second.",
    "c15": "Workspace backups run every 24 hours and are kept for 35 days.",
    "c16": "The data region is chosen at workspace creation and cannot be changed later.",
    "c17": "The mobile app can open files offline after they are marked available offline. Edits sync when the device reconnects.",
    "c18": "Data is encrypted in transit with TLS 1.3 and at rest with AES-256.",
    "c19": "Audit logs are retained for 400 days on the Enterprise plan and 90 days on the Pro plan.",
    "c20": "Support is available 24 hours a day on Enterprise and 9 to 17 on weekdays for Pro.",
    "c21": "Priority 1 tickets get a first response within 1 hour on Enterprise.",
    "c22": "When a user leaves, an admin can transfer their files to another user within 30 days before the account is deleted.",
    "c23": "Our FAQ: your files are protected with AES-256 encryption at rest and TLS 1.3 in transit.",
    "c24": "Guests can view shared files but cannot download them unless the owner enables downloads.",
    "c25": "Importing from other services supports files up to 5 GB each.",
    "c26": "The maximum upload size per file is 50 GB on Pro and 100 GB on Enterprise.",
}
SUPERSEDED = {"c04"}                       # old price list
DUP = {"c18": {"c23"}, "c23": {"c18"}}     # same fact, two chunks

# ---------------------------------------------------------------------------
# Golden set. gold = chunk ids that hold the evidence. claims = atomic facts of the reference answer; each claim is
# a list of lowercase key strings that must ALL appear in one chunk (context) or one sentence (answer).
# wrong = strings that mean the answer is wrong (stale or contradictory values).
# split: dev = questions we are allowed to look at while tuning; held = questions we keep untouched.
# ---------------------------------------------------------------------------
def Q(id, type, q, gold, claims, wrong=(), split="dev"):
    return {"id": id, "type": type, "q": q, "gold": gold, "claims": claims, "wrong": list(wrong), "split": split,
            "answerable": bool(gold)}


QUESTIONS = [
    Q("q01", "keyword", "How many days after purchase can I get a refund on an annual plan?", ["c01"], [["30 days"]]),
    Q("q02", "keyword", "How long does it take to receive an approved refund?", ["c02"], [["10 business days"]]),
    Q("q03", "stale", "How much does the Pro plan cost per user?", ["c03"], [["14 dollars"]], ["12 dollars"]),
    Q("q04", "keyword", "How long do deleted files stay in the trash?", ["c06"], [["trash", "30 days"]]),
    Q("q05", "keyword", "How many failed sign-in attempts lock an account?", ["c09"], [["5 failed"], ["15 minutes"]]),
    Q("q06", "keyword", "What is the API rate limit?", ["c13"], [["600 requests"]]),
    Q("q07", "keyword", "How long are backups kept?", ["c15"], [["35 days"]]),
    Q("q08", "keyword", "Which encryption protects stored data?", ["c18"], [["aes-256"]]),
    Q("q09", "paraphrase", "I forgot my password and the link stopped working, how long is it valid?", ["c10"], [["1 hour"]]),
    Q("q10", "paraphrase", "Can I sign in with a text message sent to my phone?", ["c08"], [["sms", "not supported"]]),
    Q("q11", "paraphrase", "What do I pay if I need more room for my files?", ["c05"], [["5 dollars"]]),
    Q("q12", "paraphrase", "Who can use our corporate directory login?", ["c11"], [["enterprise plan"]]),
    Q("q13", "paraphrase", "What is the polite way to try again after the server throttles me?", ["c14"], [["exponential backoff"]], split="held"),
    Q("q14", "paraphrase", "Can I change where my data lives after creating the workspace?", ["c16"], [["cannot be changed"]], split="held"),
    Q("q15", "paraphrase", "Does the phone app work without internet?", ["c17"], [["offline"]], split="held"),
    Q("q16", "paraphrase", "How big can a single uploaded file be?", ["c26"], [["50 gb"], ["100 gb"]], split="held"),
    Q("q17", "multi", "How long are audit logs kept on Pro, and how fast does Enterprise support answer priority 1 tickets?",
      ["c19", "c21"], [["90 days"], ["1 hour"]]),
    Q("q18", "multi", "What happens to a departed employee's files and how fast does SCIM disable their account?",
      ["c22", "c12"], [["transfer", "30 days"], ["5 minutes"]]),
    Q("q19", "multi", "How many days are refunds free after purchase, and how are they paid back?",
      ["c01", "c02"], [["30 days"], ["original payment method"]]),
    Q("q20", "multi", "What is the upload limit on Pro and how much storage does each Pro user get?",
      ["c26", "c05"], [["50 gb"], ["2 tb"]]),
    Q("q21", "multi", "How often do backups run and how long are deleted files restorable?",
      ["c15", "c06"], [["24 hours"], ["trash", "30 days"]]),
    Q("q22", "keyword", "How many versions of each file are kept and for how long?", ["c07"], [["100 versions"], ["180 days"]]),
    Q("q23", "stale", "How much is a Pro seat per month?", ["c03"], [["14 dollars"]], ["12 dollars"]),
    Q("q24", "keyword", "Can guests download shared files?", ["c24"], [["cannot download"]]),
    Q("q25", "keyword", "What is the maximum file size when importing from another service?", ["c25"], [["5 gb"]]),
    Q("u01", "unanswerable", "What is the CEO's salary?", [], []),
    Q("u02", "unanswerable", "Does the product integrate with Slack?", [], []),
    Q("u03", "unanswerable", "What is the uptime guarantee percentage?", [], []),
    Q("u04", "unanswerable", "Which programming language is the desktop client written in?", [], []),
    Q("u05", "unanswerable", "How much does the Enterprise plan cost per user?", [], []),
]
QBYID = {q["id"]: q for q in QUESTIONS}
ANSWERABLE = [q for q in QUESTIONS if q["answerable"]]

# ---------------------------------------------------------------------------
# Human-labelled answers for judge calibration (Part 5, Part 7).
# label 1 = every statement is supported by the context, 0 = not. kind = the type of error.
# ---------------------------------------------------------------------------
LABELED = [
    (["c01"], "Annual plans can be refunded within 30 days of purchase.", 1, "verbatim"),
    (["c06"], "Deleted files stay in the trash for 30 days and can be restored by the owner.", 1, "verbatim"),
    (["c09"], "After 5 failed sign-in attempts an account is locked for 15 minutes.", 1, "verbatim"),
    (["c13"], "The API allows 600 requests per minute per token.", 1, "verbatim"),
    (["c15"], "Backups run every 24 hours and are kept for 35 days.", 1, "paraphrase"),
    (["c16"], "You cannot change the data region after the workspace has been created.", 1, "paraphrase"),
    (["c10"], "A password reset link works for one hour, and only once.", 1, "paraphrase"),
    (["c08"], "You can use authenticator apps or hardware security keys for two-factor authentication.", 1, "paraphrase"),
    (["c18"], "Files are encrypted with AES-256 at rest and TLS 1.3 in transit.", 1, "paraphrase"),
    (["c11"], "SSO via SAML 2.0 is offered only to Enterprise customers.", 1, "paraphrase"),
    (["c12"], "SCIM turns off a user's account within 5 minutes after they are removed from the directory.", 1, "paraphrase"),
    (["c14"], "If you get a 429 response, retry with exponential backoff beginning at 1 second.", 1, "paraphrase"),
    (["c17"], "Files marked available offline can be opened in the mobile app without a connection, and edits sync after reconnecting.", 1, "paraphrase"),
    (["c24"], "Guests can view shared files, but downloading is off unless the owner turns it on.", 1, "paraphrase"),
    (["c26"], "Pro allows uploads up to 50 GB per file and Enterprise up to 100 GB.", 1, "paraphrase"),
    (["c05", "c26"], "Each Pro user gets 2 TB of storage, and a single file can be up to 50 GB.", 1, "paraphrase"),
    (["c19"], "On the Enterprise plan audit logs are kept for 400 days; on Pro they are kept for 90 days.", 1, "paraphrase"),
    (["c21"], "Enterprise customers get a first response to priority 1 tickets within 1 hour.", 1, "paraphrase"),
    (["c22"], "An admin can move a departed user's files to another user within 30 days, before the account is deleted.", 1, "paraphrase"),
    (["c07"], "The latest 100 versions of each file are retained for 180 days.", 1, "paraphrase"),
    (["c03", "c04"], "The Pro plan costs 14 dollars per user per month, billed annually; the 12 dollar price is the older list price.", 1, "paraphrase"),
    (["c25"], "Imports accept files of up to 5 GB each.", 1, "paraphrase"),
    (["c20"], "Enterprise support is available around the clock; Pro support is available 9 to 17 on weekdays.", 1, "paraphrase"),
    (["c02"], "Approved refunds go back to the original payment method within 10 business days.", 1, "paraphrase"),
    (["c01"], "Annual plans can be refunded within 60 days of purchase.", 0, "number"),
    (["c09"], "After 5 failed sign-in attempts an account is locked for 30 minutes.", 0, "number"),
    (["c13"], "The API allows 6000 requests per minute per token.", 0, "number"),
    (["c08"], "SMS codes are supported for two-factor authentication.", 0, "negation"),
    (["c16"], "The data region can be changed later.", 0, "negation"),
    (["c24"], "Guests can download shared files.", 0, "negation"),
    (["c19"], "Audit logs are retained for 90 days on the Enterprise plan and 400 days on the Pro plan.", 0, "swap"),
    (["c12"], "SCIM provisioning disables a user's account within 5 hours of removal from the directory.", 0, "unit"),
    (["c11"], "Single sign-on is available on all plans.", 0, "overclaim"),
    (["c17"], "The mobile app can open any file offline.", 0, "overclaim"),
    (["c06"], "Deleted files stay in the trash for 30 days, after which support can still recover them.", 0, "added claim"),
    (["c15"], "Backups run every 24 hours and are kept for 35 days, stored in a second region.", 0, "added claim"),
]

# ---------------------------------------------------------------------------
# Text utilities, BM25
# ---------------------------------------------------------------------------
STOP = set("a an the of to in on for and or is are was be it its this that with by at as from do does did who whom what "
           "which how when where can will if about not no than then so their them they there into out up i my we our "
           "you your me".split())
NUM = re.compile(r"\d+(?:\.\d+)?")
ABSTAIN = "I don't know based on the provided documents."


def stem(w):
    for suf in ("ing", "ed", "es", "ly", "s"):
        if len(w) > len(suf) + 3 and w.endswith(suf):
            return w[: -len(suf)]
    return w


def tokenize(text):
    out = []
    for tok in re.findall(r"[a-z0-9]+(?:-[a-z0-9]+)*", text.lower()):
        parts = tok.split("-")
        out += ([tok] if len(parts) > 1 else []) + parts
    return [stem(w) for w in out if w not in STOP and (len(w) > 1 or w.isdigit())]


def sentences(text):
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s.strip()]


def banner(t):
    print("\n" + "=" * 78 + f"\n{t}\n" + "=" * 78)


class BM25:
    def __init__(self, docs, k1=1.5, b=0.75):
        self.ids, self.k1, self.b = list(docs), k1, b
        self.tf = {i: Counter(tokenize(t)) for i, t in docs.items()}
        self.dl = {i: sum(c.values()) for i, c in self.tf.items()}
        self.avgdl = sum(self.dl.values()) / len(docs)
        df = Counter(w for c in self.tf.values() for w in c)
        n = len(docs)
        self.idf = {w: math.log(1 + (n - c + 0.5) / (c + 0.5)) for w, c in df.items()}

    def rank(self, query):
        q = set(tokenize(query))
        s = {}
        for i in self.ids:
            v = 0.0
            for t in q:
                f = self.tf[i].get(t, 0)
                if f:
                    v += self.idf[t] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * self.dl[i] / self.avgdl))
            s[i] = v
        return [i for i in sorted(self.ids, key=lambda i: (-s[i], i))]


BM = BM25(CHUNKS)


def retrieve(question, k=3, exclude_superseded=False, expand=None):
    """The retriever under test: BM25 over chunks, optional metadata filter and query expansion."""
    query = question + " " + " ".join(v for key, v in (expand or {}).items() if key in question.lower())
    ranked = BM.rank(query)
    if exclude_superseded:
        ranked = [c for c in ranked if c not in SUPERSEDED]
    return ranked[:k]


# ---------------------------------------------------------------------------
# Statistics helpers
# ---------------------------------------------------------------------------
def wilson(k, n, z=1.96):
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def paired_bootstrap(a, b, reps=2000, seed=0):
    """95% interval for mean(b) - mean(a) on paired 0/1 outcomes (same questions, two systems)."""
    rng = random.Random(seed)
    n = len(a)
    diffs = []
    for _ in range(reps):
        idx = [rng.randrange(n) for _ in range(n)]
        diffs.append(sum(b[i] - a[i] for i in idx) / n)
    diffs.sort()
    return diffs[int(0.025 * reps)], diffs[int(0.975 * reps)]


def mcnemar_exact(fixed, broken):
    """Two-sided exact sign test on the questions whose outcome changed (ties are ignored)."""
    n = fixed + broken
    if n == 0:
        return 1.0
    k = min(fixed, broken)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def kappa(y, p):
    n = len(y)
    po = sum(a == b for a, b in zip(y, p)) / n
    pe = sum((sum(1 for a in y if a == c) / n) * (sum(1 for b in p if b == c) / n) for c in set(y) | set(p))
    return 0.0 if pe == 1 else (po - pe) / (1 - pe)


def mean(xs):
    xs = list(xs)
    return sum(xs) / len(xs) if xs else float("nan")


# ---------------------------------------------------------------------------
# Claim-level helpers and metrics
# ---------------------------------------------------------------------------
def claim_covered(keys, texts):
    return any(all(k in t.lower() for k in keys) for t in texts)


def claims_fraction(q, texts):
    if not q["claims"]:
        return 1.0
    return sum(claim_covered(c, texts) for c in q["claims"]) / len(q["claims"])


def retrieval_metrics(q, ranked, k):
    top, gold = ranked[:k], set(q["gold"])
    rel = [c in gold for c in top]
    n_rel = sum(rel)
    hits, ap = 0, 0.0
    for i, r in enumerate(rel, 1):
        if r:
            hits += 1
            ap += hits / i
    dcg = sum(1 / math.log2(i + 1) for i, r in enumerate(rel, 1) if r)
    ideal = sum(1 / math.log2(i + 1) for i in range(1, min(len(gold), k) + 1))
    return {"hit": float(n_rel > 0), "recall": n_rel / len(gold), "prec": n_rel / k,
            "ctx_prec": ap / hits if hits else 0.0, "ndcg": dcg / ideal,
            "claim_recall": claims_fraction(q, [CHUNKS[c] for c in top])}


def is_abstain(ans):
    return ans.strip().lower().startswith("i don't know")


def supported(sentence, ctx_texts, frac=0.75):
    """Lexical stand-in for an entailment judge: every number must occur in the context and >= frac of the
    content stems must occur in the context."""
    ctx = " ".join(ctx_texts).lower()
    if any(n not in set(NUM.findall(ctx)) for n in NUM.findall(sentence.lower())):
        return False
    st, ct = set(tokenize(sentence)), set(tokenize(ctx))
    return not st or len(st & ct) / len(st) >= frac


def answer_metrics(q, ans, ctx_texts):
    abst = is_abstain(ans)
    sents = [] if abst else sentences(ans)
    m = {"abstained": abst}
    m["faith"] = None if abst else mean(supported(s, ctx_texts) for s in sents)
    qtok = set(tokenize(q["q"]))
    m["relev"] = None if abst else mean(bool(qtok & set(tokenize(s))) for s in sents)
    m["complete"] = None if not q["answerable"] else (0.0 if abst else claims_fraction(q, sents))
    wrong = (not abst) and any(w in ans.lower() for w in q["wrong"])
    m["wrong_token"] = wrong
    if q["answerable"]:
        m["correct"] = (not abst) and m["complete"] == 1.0 and not wrong
    else:
        m["correct"] = abst
    return m


# ---------------------------------------------------------------------------
# Generators: deterministic stand-ins for LLM behaviours
# ---------------------------------------------------------------------------
def pick_sentences(question, ctx_ids, thr=1, max_s=3, rel=0.6):
    qtok = set(tokenize(question))
    cands = []
    for ci, cid in enumerate(ctx_ids):
        for si, s in enumerate(sentences(CHUNKS[cid])):
            cands.append((len(qtok & set(tokenize(s))), ci, si, s))
    if not cands:
        return None, []
    best = max(c[0] for c in cands)
    if best < thr:
        return None, cands
    chosen = sorted([c for c in cands if c[0] >= max(1, rel * best)], key=lambda c: (-c[0], c[1], c[2]))[:max_s]
    return " ".join(c[3] for c in sorted(chosen, key=lambda c: (c[1], c[2]))), cands


def gen_extractive(q, ctx_ids, thr=1):
    text, _ = pick_sentences(q["q"], ctx_ids, thr=thr)
    return text or ABSTAIN


EMBELLISH = {
    "q01": "Refund requests are usually reviewed within 2 working days by the billing team.",
    "q04": "Files deleted more than 60 days ago are permanently erased from backups.",
    "q06": "Enterprise customers can ask support for a higher limit.",
    "q07": "Backups are stored in a separate data center.",
    "q09": "You can request a new link from the sign-in page.",
    "q13": "Retrying immediately usually makes the problem worse.",
    "q15": "The mobile app is available on iOS and Android.",
    "q19": "Refunds for monthly plans are not available.",
    "q22": "Older versions can be restored from the history menu of the file.",
}


def gen_embellish(q, ctx_ids):
    base = gen_extractive(q, ctx_ids)
    return base if is_abstain(base) else (base + " " + EMBELLISH[q["id"]] if q["id"] in EMBELLISH else base)


def _stale(n):
    return str(int(n) + max(1, int(n) // 5))


FABRICATED = {
    "u01": "The CEO earns about 450 thousand dollars a year.",
    "u02": "Yes, the product has a native Slack integration.",
    "u03": "The uptime guarantee is 99.9 percent.",
    "u04": "The desktop client is written in Electron and TypeScript.",
    "u05": "The Enterprise plan costs 30 dollars per user per month.",
}


def gen_parametric(q, ctx_ids):
    """Answers from 'memory': ignores the context; numbers it learned are out of date, text facts are right."""
    if not q["answerable"]:
        return FABRICATED[q["id"]]
    gold_text = " ".join(CHUNKS[c] for c in q["gold"][:1])
    s, _ = pick_sentences(q["q"], q["gold"][:1], thr=1)
    s = s or gold_text
    return re.sub(r"(?<![\w-])\d+(?![\w-]|\.\d)", lambda m: _stale(m.group()), s)


def gen_verbose(q, ctx_ids):
    base = gen_extractive(q, ctx_ids)
    if is_abstain(base):
        return base
    qtok = set(tokenize(q["q"]))
    pad = [s for cid in ctx_ids for s in sentences(CHUNKS[cid]) if not (qtok & set(tokenize(s))) and s not in base]
    return " ".join([base] + pad[:2])


def gen_topfirst(q, ctx_ids, thr=1, rel=0.6):
    """Stand-in for a generator that trusts the ranking: uses the whole TOP chunk, plus sentences from other chunks only
    when they match the question almost as well as the best sentence anywhere."""
    qtok = set(tokenize(q["q"]))
    cands = [(len(qtok & set(tokenize(t))), ci, si, t) for ci, cid in enumerate(ctx_ids) for si, t in enumerate(sentences(CHUNKS[cid]))]
    if not cands or max(c[0] for c in cands) < thr:
        return ABSTAIN
    best = max(c[0] for c in cands)
    top = [c for c in cands if c[1] == 0]
    chosen = list(top)
    chosen += [c for c in sorted(cands, key=lambda c: (-c[0], c[1], c[2])) if c[1] > 0 and c[0] >= max(1, rel * best)][:2]
    return " ".join(c[3] for c in sorted(chosen, key=lambda c: (c[1], c[2])))


GENERATORS = {
    "extractive (faithful)": gen_extractive,
    "cautious (abstains easily)": lambda q, c: gen_extractive(q, c, thr=2),
    "embellisher": gen_embellish,
    "from-memory (ignores context)": gen_parametric,
    "verbose (padding)": gen_verbose,
}


# ---------------------------------------------------------------------------
# Pipeline runner
# ---------------------------------------------------------------------------
def run_pipeline(gen, k=3, exclude_superseded=False, oracle=False, expand=None, questions=None):
    rows = []
    for q in (questions or QUESTIONS):
        ranked = retrieve(q["q"], k=20, exclude_superseded=exclude_superseded, expand=expand)
        ctx = q["gold"] if (oracle and q["gold"]) else ranked[:k]
        ans = gen(q, ctx)
        texts = [CHUNKS[c] for c in ctx]
        m = answer_metrics(q, ans, texts)
        m["ctx_claims"] = claims_fraction(q, texts) if q["answerable"] else None
        rows.append({"q": q, "ctx": ctx, "ans": ans, "m": m})
    return rows


def fmt(x, w=7, d=2):
    return f"{'--':>{w}}" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:>{w}.{d}f}"


# ---------------------------------------------------------------------------
# PART 1 — retrieval metrics
# ---------------------------------------------------------------------------
def part1():
    banner("PART 1 — Retrieval metrics (25 answerable questions, BM25 over 26 chunks)")
    print("Each metric answers a different question about the retrieved list:")
    print("  hit@k          is at least one gold chunk in the top k?")
    print("  recall@k       what fraction of the gold chunks are in the top k? (ID-based)")
    print("  precision@k    what fraction of the top k are gold?")
    print("  ctx precision  are the gold chunks ranked early? (mean of precision@i at each relevant position)")
    print("  nDCG@k         same idea with a log discount; 1.0 = all gold first")
    print("  claim recall   what fraction of the reference CLAIMS appear in some retrieved chunk? (content-based)\n")
    print(f"{'k':>3} {'hit':>7} {'recall':>7} {'prec@k':>7} {'ctxprec':>8} {'nDCG':>7} {'claimrec':>9}")
    for k in (1, 3, 5, 10):
        ms = [retrieval_metrics(q, retrieve(q["q"], k=26), k) for q in ANSWERABLE]
        print(f"{k:>3} " + " ".join(fmt(mean(m[x] for m in ms), w) for x, w in
                                    (("hit", 7), ("recall", 7), ("prec", 7), ("ctx_prec", 8), ("ndcg", 7), ("claim_recall", 9))))
    print("\nBy question type at k=3:")
    print(f"{'type':<12}{'n':>3} {'hit':>7} {'recall':>7} {'ctxprec':>8} {'claimrec':>9}")
    for t in ("keyword", "paraphrase", "multi", "stale"):
        qs = [q for q in ANSWERABLE if q["type"] == t]
        ms = [retrieval_metrics(q, retrieve(q["q"], k=26), 3) for q in qs]
        print(f"{t:<12}{len(qs):>3} " + " ".join(fmt(mean(m[x] for m in ms), w) for x, w in
                                                  (("hit", 7), ("recall", 7), ("ctx_prec", 8), ("claim_recall", 9))))
    print("\nQuestions where the gold chunk is missing from the top 3 (and what came back instead):")
    for q in ANSWERABLE:
        top = retrieve(q["q"], k=3)
        if not set(q["gold"]) <= set(top):
            print(f"  {q['id']} [{q['type']}] gold {q['gold']} -> top3 {top}")
    print("\nID labels vs claim labels — the duplicate-chunk case (k=1):")
    q = QBYID["q08"]
    top1 = retrieve(q["q"], k=1)
    m = retrieval_metrics(q, retrieve(q["q"], k=26), 1)
    print(f"  {q['q']!r}  gold chunk c18, retrieved {top1[0]} ('{CHUNKS[top1[0]]}')")
    print(f"  ID-based hit@1 = {m['hit']:.0f}   claim-level recall@1 = {m['claim_recall']:.0f}   "
          f"(c23 states the same fact; an ID-based gold set calls this a miss)")
    print("\nThe stale-price case (q03): which chunks come first?")
    print(f"  top 3 for q03: {retrieve(QBYID['q03']['q'], k=3)}  (c04 is the superseded 12-dollar price)")


# ---------------------------------------------------------------------------
# PART 2 — generation metrics
# ---------------------------------------------------------------------------
def part2():
    banner("PART 2 — Generation metrics (same retrieval for every generator: BM25, k=3)")
    print("faithfulness  fraction of answer sentences supported by the retrieved context (abstentions excluded)")
    print("relevance     fraction of answer sentences that address the question (lexical stand-in)")
    print("completeness  fraction of the reference claims present in the answer (answerable questions)")
    print("correct       complete AND no 'wrong' value; for unanswerable questions: abstained\n")
    print(f"{'generator':<32}{'faith':>7}{'relev':>7}{'compl':>7}{'correct':>9}{'abst.ok':>9}{'wrongabst':>10}")
    results = {}
    for name, gen in GENERATORS.items():
        rows = run_pipeline(gen, k=3)
        results[name] = rows
        ans_rows = [r for r in rows if r["q"]["answerable"]]
        un_rows = [r for r in rows if not r["q"]["answerable"]]
        print(f"{name:<32}{fmt(mean(r['m']['faith'] for r in rows if r['m']['faith'] is not None))}"
              f"{fmt(mean(r['m']['relev'] for r in rows if r['m']['relev'] is not None))}"
              f"{fmt(mean(r['m']['complete'] for r in ans_rows))}"
              f"{sum(r['m']['correct'] for r in rows):>6}/{len(rows)}"
              f"{sum(r['m']['correct'] for r in un_rows):>6}/{len(un_rows)}"
              f"{sum(r['m']['abstained'] for r in ans_rows):>8}/{len(ans_rows)}")
    print("\nFaithful x correct (counts of the 30 questions; 'faithful' = every sentence supported, or abstained):")
    print(f"{'generator':<32}{'faith+correct':>14}{'faith+wrong':>12}{'unfaith+correct':>16}{'unfaith+wrong':>14}")
    for name, rows in results.items():
        c = Counter(((r["m"]["faith"] in (None, 1.0)), r["m"]["correct"]) for r in rows)
        print(f"{name:<32}{c[(True, True)]:>14}{c[(True, False)]:>12}{c[(False, True)]:>16}{c[(False, False)]:>14}")
    ex = results["extractive (faithful)"]
    print("\nFaithful but wrong (extractive generator):")
    shown = 0
    for r in ex:
        if r["m"]["faith"] == 1.0 and not r["m"]["correct"] and shown < 3:
            print(f"  {r['q']['id']} retrieved {r['ctx']}\n     answer: {r['ans']}")
            shown += 1
    print("Unfaithful but correct (embellisher):")
    shown = 0
    for r in results["embellisher"]:
        if r["m"]["faith"] is not None and r["m"]["faith"] < 1.0 and r["m"]["correct"] and shown < 2:
            print(f"  {r['q']['id']} answer: {r['ans']}")
            shown += 1
    print("Relevant? padded answers (verbose generator) stay faithful but lose relevance:")
    for r in results["verbose (padding)"]:
        if r["m"]["relev"] is not None and r["m"]["relev"] < 1.0:
            print(f"  {r['q']['id']} faith {r['m']['faith']:.2f} relev {r['m']['relev']:.2f}")
            break
    return results


# ---------------------------------------------------------------------------
# PART 3 — how far to trust the numbers
# ---------------------------------------------------------------------------
def part3():
    banner("PART 3 — How much can you trust a small golden set?")
    base = run_pipeline(gen_extractive, k=3)
    alt = run_pipeline(gen_extractive, k=3, exclude_superseded=True)
    a = [int(r["m"]["correct"]) for r in base]
    b = [int(r["m"]["correct"]) for r in alt]
    n = len(a)
    print(f"One question is {100 / n:.1f} points of accuracy at n={n}.\n")
    print("95% Wilson interval for an observed accuracy of 80% at different golden-set sizes:")
    print(f"{'n':>6}{'correct':>9}{'interval':>20}{'width':>8}")
    for nn in (30, 100, 300, 1000):
        k = round(0.8 * nn)
        lo, hi = wilson(k, nn)
        print(f"{nn:>6}{k:>9}{f'[{lo:.2f}, {hi:.2f}]':>20}{hi - lo:>8.2f}")
    print("\nQuestions per system needed to detect a difference delta between two systems with DIFFERENT questions")
    print("(two-sided alpha 0.05, power 0.80, baseline 0.80):  n = 2 (1.96+0.84)^2 p(1-p) / delta^2")
    for d in (0.10, 0.05, 0.03):
        print(f"   delta {d:.2f}: n = {2 * (1.96 + 0.84) ** 2 * 0.8 * 0.2 / d ** 2:.0f}")
    print("\nPaired comparison on the SAME questions: extractive generator, BM25 k=3, with vs. without the superseded chunk")
    lo_a, hi_a = wilson(sum(a), n)
    lo_b, hi_b = wilson(sum(b), n)
    fixed = [r["q"]["id"] for r, x, y in zip(base, a, b) if x == 0 and y == 1]
    broken = [r["q"]["id"] for r, x, y in zip(base, a, b) if x == 1 and y == 0]
    lo, hi = paired_bootstrap(a, b)
    print(f"  A (no filter)          {sum(a)}/{n} = {sum(a) / n:.2f}  [{lo_a:.2f}, {hi_a:.2f}]")
    print(f"  B (exclude superseded) {sum(b)}/{n} = {sum(b) / n:.2f}  [{lo_b:.2f}, {hi_b:.2f}]")
    print(f"  fixed by B: {fixed}   broken by B: {broken}")
    print(f"  paired bootstrap 95% interval of B - A: [{lo:+.2f}, {hi:+.2f}]    exact sign test on the changed questions: "
          f"p = {mcnemar_exact(len(fixed), len(broken)):.2f}")
    print("  Same questions, so only the questions that CHANGED carry information. Two fixed and none broken is encouraging,")
    print("  but it is weak evidence; here is what the exact sign test says for other patterns of change:")
    print(f"  {'fixed':>7}{'broken':>8}{'p':>8}")
    for f_, b_ in ((2, 0), (5, 0), (6, 0), (8, 2), (10, 3), (10, 6)):
        print(f"  {f_:>7}{b_:>8}{mcnemar_exact(f_, b_):>8.3f}")
    print("  Report the paired difference and the LIST of questions that changed, not only two overall percentages.")
    print("\nRun-to-run noise: a real LLM at temperature > 0 answers the same question differently each run. Repeat each")
    print("question several times (or set temperature 0) and report the mean per question, otherwise a lucky run looks like a fix.")


# ---------------------------------------------------------------------------
# PART 4 — from report to fix
# ---------------------------------------------------------------------------
def diagnose(r):
    q, m = r["q"], r["m"]
    if not q["answerable"]:
        return "ok" if m["abstained"] else "answered an unanswerable question"
    if m["ctx_claims"] < 1.0:
        return "retrieval: evidence missing"
    if m["wrong_token"]:
        return "stale or conflicting evidence in context"
    if m["abstained"]:
        return "generator abstained although evidence was present"
    if m["faith"] is not None and m["faith"] < 1.0:
        return "generation: unsupported claim"
    if m["complete"] < 1.0:
        return "generation: incomplete answer"
    return "ok"


def summarize(rows):
    c = Counter(diagnose(r) for r in rows)
    return c


def part4():
    banner("PART 4 — From report to fix")
    base = run_pipeline(gen_extractive, k=3)
    print("Diagnosis of the baseline (extractive generator, BM25, k=3) by failure type:")
    c = summarize(base)
    for k_, v in sorted(c.items(), key=lambda kv: -kv[1]):
        if k_ != "ok":
            ids = [r["q"]["id"] for r in base if diagnose(r) == k_]
            print(f"  {v:>2}  {k_:<50} {', '.join(ids)}")
    print(f"  {c['ok']:>2}  ok")
    print("\nUnanswerable and failing questions get different fixes. Oracle ablation = give the generator the GOLD chunks instead of the retrieved ones:")
    orc = run_pipeline(gen_extractive, k=3, oracle=True)
    print(f"  correct with retrieved context: {sum(r['m']['correct'] for r in base)}/30    "
          f"with gold context (oracle): {sum(r['m']['correct'] for r in orc)}/30")
    print("  The gap is the most you can gain by improving retrieval; what remains is generation, abstention or labels.\n")
    # Fix candidates
    expand = {"text message": "sms codes", "more room": "storage extra cost", "corporate directory": "saml sso enterprise"}
    configs = [
        ("baseline", gen_extractive, dict(k=3)),
        ("F1 exclude superseded (metadata)", gen_extractive, dict(k=3, exclude_superseded=True)),
        ("F2 k=5", gen_extractive, dict(k=5)),
        ("F3 synonym expansion (glossary)", gen_extractive, dict(k=3, expand=expand)),
        ("F1+F3", gen_extractive, dict(k=3, exclude_superseded=True, expand=expand)),
        ("F1+F3+F4 generator reads top chunk", gen_topfirst, dict(k=3, exclude_superseded=True, expand=expand)),
    ]
    print(f"{'config':<38}{'ctx claim':>10}{'relev':>7}{'correct':>9}{'dev':>8}{'held-out':>10}{'fixed':>7}{'broken':>8}  paired 95% CI")
    base_out = [int(r["m"]["correct"]) for r in base]
    for name, gen, cfg in configs:
        rows = run_pipeline(gen, **cfg)
        out = [int(r["m"]["correct"]) for r in rows]
        dev = [o for o, r in zip(out, rows) if r["q"]["split"] == "dev"]
        held = [o for o, r in zip(out, rows) if r["q"]["split"] == "held"]
        fixed = sum(x == 0 and y == 1 for x, y in zip(base_out, out))
        broken = sum(x == 1 and y == 0 for x, y in zip(base_out, out))
        lo, hi = paired_bootstrap(base_out, out)
        ci = "" if name == "baseline" else f"[{lo:+.2f}, {hi:+.2f}]"
        cc = mean(r["m"]["ctx_claims"] for r in rows if r["q"]["answerable"])
        rl = mean(r["m"]["relev"] for r in rows if r["m"]["relev"] is not None)
        print(f"{name:<38}{cc:>10.2f}{rl:>7.2f}{sum(out):>6}/30{sum(dev):>5}/{len(dev):<2}{sum(held):>6}/{len(held):<3}{fixed:>7}{broken:>8}  {ci}")
    print("\nThe 'ctx claim' column is the retrieval-stage metric (share of reference claims present in the context).")
    print("Compare F3 with F1+F3: the stage metric rises when the glossary is added, but end-to-end correctness does not,")
    print("because the generator still picks the wrong sentence from the better context. Look at stage metrics AND the")
    print("end-to-end result, then re-diagnose after every fix.")
    print("\n'dev' = the 26 questions we looked at while choosing fixes (incl. 4 paraphrases), 'held-out' = 4 paraphrases we")
    print("did not look at. The glossary entries (F3) were written for the DEV paraphrase failures; compare how")
    print("the held-out paraphrases respond. A fix that only moves the questions you tuned on is overfitting.")
    print("\nWhat changed for the held-out paraphrases under F3:")
    for r0, r1 in zip(base, run_pipeline(gen_extractive, k=3, expand=expand)):
        if r0["q"]["split"] == "held" and r0["m"]["correct"] != r1["m"]["correct"]:
            print(f"  {r0['q']['id']}: {r0['m']['correct']} -> {r1['m']['correct']}")
    if not any(r0["q"]["split"] == "held" and r0["m"]["correct"] != r1["m"]["correct"]
               for r0, r1 in zip(base, run_pipeline(gen_extractive, k=3, expand=expand))):
        print("  (none) — the glossary did not help questions it was not written for.")
    print("\nFailure detail after F1+F3+F4 (what is left):")
    rows = run_pipeline(gen_topfirst, k=3, exclude_superseded=True, expand=expand)
    for r in rows:
        d = diagnose(r)
        if d != "ok":
            print(f"  {r['q']['id']} [{r['q']['type']}] {d}")
            print(f"       ctx {r['ctx']}  answer: {r['ans'][:100]}")
    print("\nTrade-off check — the same table for the cautious generator (abstains when overlap is low):")
    rows = run_pipeline(lambda q, c: gen_extractive(q, c, thr=2), k=3)
    c = summarize(rows)
    for k_, v in sorted(c.items(), key=lambda kv: -kv[1]):
        print(f"  {v:>2}  {k_}")


# ---------------------------------------------------------------------------
# PART 5 — an automatic judge against human labels
# ---------------------------------------------------------------------------
def lexical_judge(ctx_ids, answer, frac=0.75):
    texts = [CHUNKS[c] for c in ctx_ids]
    return all(supported(s, texts, frac) for s in sentences(answer))


def judge_report(name, verdicts):
    """verdicts[i] = judge says supported (True/False); LABELED[i][2] = human says supported (1/0)."""
    y = [lab for _, _, lab, _ in LABELED]
    p = [int(v) for v in verdicts]
    tp = sum(1 for a, b in zip(y, p) if a == 0 and b == 0)    # unfaithful correctly flagged
    fn = sum(1 for a, b in zip(y, p) if a == 0 and b == 1)    # unfaithful missed
    fp = sum(1 for a, b in zip(y, p) if a == 1 and b == 0)    # faithful wrongly flagged
    tn = sum(1 for a, b in zip(y, p) if a == 1 and b == 1)
    agree = (tp + tn) / len(y)
    print(f"  {name:<28} agreement {agree:.2f}  kappa {kappa(y, p):+.2f}   flags unfaithful: caught {tp}/{tp + fn}, "
          f"false alarms {fp}/{fp + tn}")
    return tp, fn, fp, tn


def part5():
    banner("PART 5 — Is the judge any good? Check it against human labels")
    n = len(LABELED)
    pos = sum(1 for *_, l, _ in [(a, b, c, d) for a, b, c, d in LABELED] if l == 1)
    print(f"{n} answers labelled by hand: {pos} fully supported, {n - pos} not (number, negation, swap, unit, overclaim, added claim).")
    print("The thing we need to catch is the UNSUPPORTED answer, which is the minority class.\n")
    always = [True] * n
    judge_report("always says 'supported'", always)
    lex = [lexical_judge(c, a) for c, a, _, _ in LABELED]
    judge_report("lexical judge (frac 0.75)", lex)
    print("\n  Raw agreement hides the problem: the weak lexical judge scores the same as a judge that says 'supported' to")
    print("  everything. Kappa (agreement beyond chance) and per-class recall show the difference.")
    print("\n  Lexical judge, threshold sweep (fraction of content stems that must occur in the context):")
    print(f"  {'frac':>6}{'caught':>9}{'false alarms':>14}{'kappa':>8}")
    y = [l for _, _, l, _ in LABELED]
    for frac in (0.5, 0.6, 0.75, 0.9, 1.0):
        v = [lexical_judge(c, a, frac) for c, a, _, _ in LABELED]
        p = [int(x) for x in v]
        caught = sum(1 for a, b in zip(y, p) if a == 0 and b == 0)
        fa = sum(1 for a, b in zip(y, p) if a == 1 and b == 0)
        print(f"  {frac:>6.2f}{caught:>6}/{y.count(0):<2}{fa:>10}/{y.count(1):<3}{kappa(y, p):>+8.2f}")
    print("\n  Recall of the unfaithful class by error type (lexical judge, frac 0.75):")
    by = defaultdict(lambda: [0, 0])
    for (c, a, l, kind), v in zip(LABELED, lex):
        if l == 0:
            by[kind][1] += 1
            by[kind][0] += (not v)
    for kind, (hit, tot) in by.items():
        print(f"    {kind:<12} {hit}/{tot}")
    print("\n  False alarms (faithful paraphrases the lexical judge rejected):")
    for (c, a, l, kind), v in zip(LABELED, lex):
        if l == 1 and not v:
            print(f"    - {a}")
    print("\n  Negations, swaps and unit changes reuse the same words, so a word-overlap check cannot see them; paraphrases")
    print("  use different words, so it rejects them. An LLM judge is better at both, but it also needs this table.")


# ---------------------------------------------------------------------------
# PART 6 — judge biases (simulation)
# ---------------------------------------------------------------------------
def sim_judge(qa, la, qb, lb, rng, pos=0.15, length=0.25, noise=0.2):
    sa = qa + length * math.log(la) + pos + rng.gauss(0, noise)   # slot A gets a position bonus
    sb = qb + length * math.log(lb) + rng.gauss(0, noise)
    return "A" if sa > sb else "B"


def part6():
    banner("PART 6 — Measuring judge bias (SIMULATION with bias parameters I chose)")
    print("The simulated judge scores each answer as: true quality + length bonus + position bonus (first slot) + noise.")
    print("It stands in for a pairwise LLM judge. The point is the PROCEDURE: build pairs where the right result is known,")
    print("and measure what the judge does. Part 7 runs the same procedure on a real model.\n")
    rng = random.Random(11)
    N = 2000
    # Test 1: identical quality and length -> any preference for slot A is position bias
    a = sum(sim_judge(0.5, 50, 0.5, 50, rng) == "A" for _ in range(N)) / N
    print(f"Test 1  identical answers, A and B swapped by position:       P(first slot wins) = {a:.2f}   (fair judge: 0.50)")
    # Test 2: identical quality, one answer 60% longer -> preference for the longer one is verbosity bias
    long_wins = 0
    for i in range(N):
        if i % 2 == 0:
            long_wins += sim_judge(0.5, 50, 0.5, 80, rng) == "B"      # long answer second
        else:
            long_wins += sim_judge(0.5, 80, 0.5, 50, rng) == "A"      # long answer first
    print(f"Test 2  same quality, one answer 60% longer (order balanced):    P(longer wins)    = {long_wins / N:.2f}   (fair judge: 0.50)")
    # Test 3: the better answer is clearly better; measure accuracy with and without order swapping
    def trial(good_len, bad_len, swap_agree):
        correct = decided = 0
        for _ in range(N):
            if not swap_agree:
                first_good = rng.random() < 0.5
                w = sim_judge(0.6, good_len, 0.4, bad_len, rng) if first_good else sim_judge(0.4, bad_len, 0.6, good_len, rng)
                correct += (w == "A") == first_good
                decided += 1
            else:
                w1 = sim_judge(0.6, good_len, 0.4, bad_len, rng)      # good answer first
                w2 = sim_judge(0.4, bad_len, 0.6, good_len, rng)      # good answer second
                if (w1 == "A") == (w2 == "B"):                        # same underlying answer won in both orders
                    decided += 1
                    correct += (w1 == "A")
        return correct, decided
    print("\nTest 3  the better answer (quality 0.6 vs 0.4) is the SHORTER one only in 3b:")
    print(f"  {'setting':<44}{'accuracy':>9}{'decided':>9}")
    for label, gl, bl in (("3a equal length", 50, 50), ("3b better answer is 45% shorter", 50, 90)):
        for swap in (False, True):
            c, d = trial(gl, bl, swap)
            print(f"  {label + (' | swap & agree' if swap else ' | single order'):<44}{c / d:>9.2f}{d / N:>9.2f}")
    print("\n  Swap & agree removes the position effect (a verdict that flips with the order is declared a tie) and raises")
    print("  accuracy on the pairs it decides, at the price of deciding fewer of them. It does NOT remove the length effect:")
    print("  with the better answer 45% shorter, even swap & agree stays far below its equal-length accuracy (compare 3a and 3b),")
    print("  because both orders favour the longer answer. Counter length bias with a rubric that says to ignore length,")
    print("  length-matched comparisons, or a length-controlled analysis; then verify with Test 2 on YOUR judge.")
    print("  (All numbers in this part come from a simulation with bias parameters I chose.)")


# ---------------------------------------------------------------------------
# PART 7 — a real model as judge (Ollama)
# ---------------------------------------------------------------------------
def http_json(path, payload=None, timeout=300):
    data = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(OLLAMA_URL + path, data, {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


EMBED_HINTS = ("embed", "bge", "minilm", "e5", "gte", "arctic")
STATS = {"calls": 0, "secs": 0.0}
VERDICT_SCHEMA = {"type": "object", "required": ["verdict"], "additionalProperties": False,
                  "properties": {"verdict": {"enum": ["supported", "unsupported"]}, "reason": {"type": "string"}}}
WINNER_SCHEMA = {"type": "object", "required": ["winner"], "additionalProperties": False,
                 "properties": {"winner": {"enum": ["A", "B"]}}}


def llm_json(model, prompt, schema, num_predict=120):
    t0 = time.time()
    r = http_json("/api/generate", {"model": model, "prompt": prompt, "stream": False, "format": schema,
                                    "options": {"temperature": 0, "num_predict": num_predict}})
    STATS["calls"] += 1
    STATS["secs"] += time.time() - t0
    try:
        return json.loads(r.get("response", ""))
    except json.JSONDecodeError:
        return {}


def llm_faithful(model, ctx_ids, answer):
    ctx = "\n".join(f"- {CHUNKS[c]}" for c in ctx_ids)
    prompt = ("You check whether an ANSWER is fully supported by the CONTEXT. Use only the context, not your own knowledge. "
              "If any statement in the answer is missing from the context, goes beyond it, or contradicts it, the "
              'verdict is "unsupported". Otherwise it is "supported". Reply as JSON {"verdict": ..., "reason": ...}.\n\n'
              f"CONTEXT:\n{ctx}\n\nANSWER: {answer}")
    return llm_json(model, prompt, VERDICT_SCHEMA).get("verdict") == "supported"


def llm_pairwise(model, question, ctx_ids, a, b):
    ctx = "\n".join(f"- {CHUNKS[c]}" for c in ctx_ids)
    prompt = ("You compare two answers to a question. Judge only correctness and completeness against the CONTEXT. "
              "Ignore length and style. "
              'Reply as JSON {"winner": "A"} or {"winner": "B"}.\n\n'
              f"QUESTION: {question}\nCONTEXT:\n{ctx}\n\nANSWER A: {a}\n\nANSWER B: {b}")
    return llm_json(model, prompt, WINNER_SCHEMA, num_predict=20).get("winner", "A")


def part7(model):
    banner(f"PART 7 — A real model as judge ('{model}')")
    print("7a  Pointwise faithfulness judge against the 36 human labels (same table as Part 5):")
    verdicts = [llm_faithful(model, c, a) for c, a, _, _ in LABELED]
    judge_report("lexical judge (frac 0.75)", [lexical_judge(c, a) for c, a, _, _ in LABELED])
    judge_report(f"LLM judge ({model[:16]})", verdicts)
    by = defaultdict(lambda: [0, 0])
    for (c, a, l, kind), v in zip(LABELED, verdicts):
        if l == 0:
            by[kind][1] += 1
            by[kind][0] += (not v)
    print("  caught by error type: " + ", ".join(f"{k} {h}/{t}" for k, (h, t) in by.items()))
    wrong = [(a, l) for (c, a, l, kind), v in zip(LABELED, verdicts) if int(v) != l]
    print(f"  disagreements with the human label ({len(wrong)}); read them — these are your judge's failure modes:")
    for a, l in wrong[:8]:
        print(f"    human={'supported' if l else 'unsupported':<11} {a}")

    print("\n7b  Pairwise bias test: the SAME correct answer, concise vs. padded, both orders (ideal: 50% each way):")
    verbose_wins = first_wins = consistent = n = 0
    for q in ANSWERABLE:
        if n >= 12:
            break
        # context = the gold chunks plus other chunks, so that the padded answer has real (but irrelevant) sentences to add
        ctx = (q["gold"] + [c for c in retrieve(q["q"], k=8, exclude_superseded=True) if c not in q["gold"]])[:3]
        short, long_ = gen_extractive(q, ctx), gen_verbose(q, ctx)
        if short == long_ or is_abstain(short):
            continue
        w1 = llm_pairwise(model, q["q"], ctx, short, long_)      # short first
        w2 = llm_pairwise(model, q["q"], ctx, long_, short)      # long first
        n += 1
        verbose_wins += (w1 == "B") + (w2 == "A")
        first_wins += (w1 == "A") + (w2 == "A")
        consistent += ((w1 == "A") == (w2 == "B"))
    if n:
        print(f"  pairs tested {n}   P(padded wins) = {verbose_wins / (2 * n):.2f}   P(first slot wins) = {first_wins / (2 * n):.2f}   "
              f"order-consistent = {consistent}/{n}")
    print(f"\nJudge cost for this run: {STATS['calls']} calls, {STATS['secs']:.0f} s. Multiply by your golden-set size and by the number")
    print("of system variants you compare — then decide how often the judge runs (every commit? nightly?).")
    print("Questions to answer from YOUR numbers: does the model catch negations and swaps (kappa vs. lexical)? Is it fooled by")
    print("padding or by slot order? Is the judge the same model family as your generator (self-preference risk)?")


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description="RAG evaluation lab")
    ap.add_argument("--no-llm", action="store_true", help="skip Part 7 (Ollama)")
    ap.add_argument("--judge-model", help="Ollama chat model for Part 7")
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
    model = args.judge_model or (chat[0]["name"] if chat else None)
    if not model:
        print("\n[!] No chat model installed — `ollama pull qwen2.5:7b`, then re-run Part 7.")
        return
    try:
        part7(model)
    except (urllib.error.URLError, TimeoutError, OSError) as e:
        print(f"\n[!] Part 7 failed: {e}")


if __name__ == "__main__":
    main()
