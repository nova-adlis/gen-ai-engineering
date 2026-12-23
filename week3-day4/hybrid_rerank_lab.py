#!/usr/bin/env python3
"""
Lab W3-D4: Hybrid search (BM25 + vectors) and reranking
=======================================================

OBJECTIVE
---------
Build every stage of a modern retrieval stack and measure what each stage buys:

  Part 1  BM25 from scratch     TF saturation, length normalization, rare-term power
  Part 2  Lexical vs. semantic  per query TYPE: who wins on IDs, paraphrases, keywords
  Part 3  Fusion                RRF vs. weighted scores vs. naive score addition;
                                the weight-tuning trap (tune on half, test on half)
  Part 4  Reranking             recall stage -> precision stage; the candidate-pool
                                ceiling; the latency bill
  Part 5  (Ollama, optional)    REAL embeddings in the same pipeline, and optionally an
                                LLM as a reranker

WHAT YOU SHOULD LEARN
---------------------
* BM25 (lexical) and dense (semantic) retrieval fail on DIFFERENT queries: lexical
  wins on identifiers, error codes and rare terms; dense wins on paraphrases.
* Hybrid search fuses the two ranked lists. Reciprocal Rank Fusion (RRF) needs no
  score calibration; weighted fusion needs normalization AND tuning.
* A reranker looks at (query, document) TOGETHER, so it is more precise than
  independent vectors — but it only reorders what retrieval found (candidate-pool
  ceiling) and costs one model call per candidate.
* The standard stack: cheap, high-recall retrieval (hybrid, top 50-200) ->
  precise reranking (top 5-10) -> LLM.

HONESTY NOTE (read this)
------------------------
Offline there is no embedding model, so Parts 1-4 use STAND-INS:
  * SimDense — a "dense" retriever built from a hand-written synonym table
    (so paraphrases match) that is deliberately BLIND to identifiers/numbers
    (blurred together). It imitates two well-documented properties of real
    embeddings; it is NOT a real model.
  * The reranker is a joint query-document FEATURE scorer (term coverage,
    proximity, early match) — a stand-in for a cross-encoder.
The corpus is 24 short documents and 20 queries: one query is worth 5 points,
so small differences are noise. The mechanics, the failure patterns and the
cost model are the point. Part 5 repeats the pipeline with real embeddings.

TECHNOLOGIES
------------
Python 3.9+ standard library only. Ollama optional (Part 5).

USAGE
-----
    python3 hybrid_rerank_lab.py --no-llm
    python3 hybrid_rerank_lab.py                                  # + Part 5 real embeddings
    python3 hybrid_rerank_lab.py --rerank-model qwen2.5:7b        # + LLM reranker (slower)
"""

import argparse
import json
import math
import re
import time
import urllib.error
import urllib.request
from collections import Counter, defaultdict

OLLAMA_URL = "http://localhost:11434"

# ---------------------------------------------------------------------------
# DATA — a software-support knowledge base (error codes, plan names, policies)
# ---------------------------------------------------------------------------
DOCS = {
    "err4012": "Error ERR-4012 means the upload token has expired. Request a new upload token from the Settings page and retry the upload.",
    "err5031": "Error ERR-5031 indicates the storage node is temporarily unavailable. The client retries automatically for up to 10 minutes.",
    "err4290": "Error ERR-4290 is returned when the API rate limit of 600 requests per minute is exceeded. Wait for the Retry-After period before sending more requests.",
    "plans":   "Plan NS-PRO-500 includes 500 GB of storage, 5 users, and priority support. Plan NS-TEAM-2000 includes 2 TB of storage and 25 users.",
    "refunds": "Subscriptions can be cancelled at any time. Annual plans are refunded pro rata within 14 days of purchase; monthly plans are not refunded.",
    "billing": "Invoices are issued on the first day of each billing period and are payable within 30 days by card or bank transfer.",
    "sso":     "Single sign-on supports SAML 2.0 and OpenID Connect. Configure the identity provider in Admin > Security and test with a pilot group before enforcing.",
    "mfa":     "Two-factor authentication can be enforced for all users. Supported methods are authenticator apps and hardware security keys; SMS codes are not supported.",
    "pwreset": "To reset a forgotten password, choose Forgot password on the sign-in page. A reset link is emailed and stays valid for 1 hour.",
    "lockout": "After 5 failed sign-in attempts an account is locked for 15 minutes. Administrators can unlock accounts immediately from the user list.",
    "trash":   "Deleted files stay in the trash for 30 days and can be restored. After that they are permanently erased and cannot be recovered.",
    "versions":"File version history keeps the last 100 versions of each file. Older versions are removed automatically.",
    "sharing": "Share links can be protected with a password and an expiry date. Links without an expiry never expire.",
    "crypto":  "All data is encrypted in transit with TLS 1.3 and at rest with AES-256. Customer-managed keys are available on enterprise plans.",
    "backup":  "Backups run nightly and are kept for 35 days. Restores of a full workspace take up to 4 hours.",
    "sync":    "The desktop sync client pauses when the battery is low. Selective sync lets you choose which folders are stored on the device.",
    "quota":   "When a workspace exceeds its storage quota, uploads are blocked but existing files remain accessible. Admins receive an email at 90 percent usage.",
    "apikeys": "API keys can be created in Developer > Keys. Keys are shown once and should be stored securely; revoke a key immediately if it is exposed.",
    "webhooks":"Webhooks deliver file events to your endpoint. Failed deliveries are retried 5 times with exponential backoff.",
    "audit":   "The service is audited annually for SOC 2 Type II and ISO 27001. Reports are available under NDA from the trust center.",
    "region":  "Workspaces can be pinned to the EU or US region. Data does not leave the chosen region except for support access approved by the customer.",
    "offboard":"When an employee leaves, an admin can transfer their files to another user and then suspend the account, freeing the seat.",
    "mobile":  "The mobile app supports offline access for starred files and requires a passcode or biometric unlock.",
    "status":  "Status updates for outages are published on the status page. Subscribe by email or webhook to receive incident notifications.",
}

# (type, query, gold doc id)
QUERIES = [
    ("id",      "ERR-4012", "err4012"),
    ("id",      "what does ERR-5031 mean", "err5031"),
    ("id",      "NS-TEAM-2000", "plans"),
    ("id",      "ERR-4290 limit", "err4290"),
    ("para",    "I forgot my login credentials, how do I get back in", "pwreset"),
    ("para",    "Can I get my money back after cancelling my yearly subscription", "refunds"),
    ("para",    "How do I recover a document I accidentally removed", "trash"),
    ("para",    "Is my information protected from eavesdropping and disk theft", "crypto"),
    ("para",    "My teammate quit, what should I do with their account", "offboard"),
    ("para",    "Who can I let log in with our company directory", "sso"),
    ("keyword", "How long are deleted files kept in the trash", "trash"),
    ("keyword", "Which authentication methods are supported for two-factor", "mfa"),
    ("keyword", "how many failed sign-in attempts lock an account", "lockout"),
    ("keyword", "How many versions of a file are kept", "versions"),
    ("keyword", "How often do backups run and how long are they kept", "backup"),
    ("keyword", "What is the API rate limit", "err4290"),
    ("mixed",   "ERR-4012 token expired how to fix", "err4012"),
    ("mixed",   "Does NS-PRO-500 include priority support", "plans"),
    ("mixed",   "webhook failed deliveries retry", "webhooks"),
    ("mixed",   "uploads blocked storage quota exceeded", "quota"),
]

# ---------------------------------------------------------------------------
# Text processing
# ---------------------------------------------------------------------------
STOP = set("a an the of to in on for and or is are was be it its this that with by at as from do does did i my me "
           "you your we our can will what when how who which if after about get have has any not no than then so "
           "their them they there into out up".split())


def stem(w):
    for suf in ("ing", "ed", "es", "ly", "s"):
        if len(w) > len(suf) + 3 and w.endswith(suf):
            return w[: -len(suf)]
    return w


def tokenize(text):
    """Lowercase; keep hyphenated identifiers as ONE token plus their parts (ERR-4012 -> err-4012, err, 4012)."""
    out = []
    for tok in re.findall(r"[a-z0-9]+(?:-[a-z0-9]+)*", text.lower()):
        parts = tok.split("-")
        out += ([tok] if len(parts) > 1 else []) + parts
    return [stem(w) for w in out if w not in STOP]


def banner(t):
    print("\n" + "=" * 78 + f"\n{t}\n" + "=" * 78)


# ---------------------------------------------------------------------------
# PART 1 — BM25
# ---------------------------------------------------------------------------
class BM25:
    """
    score(q, d) = sum over query terms t of  IDF(t) * tf*(k1+1) / (tf + k1*(1 - b + b*|d|/avgdl))
      IDF(t) = ln(1 + (N - df + 0.5)/(df + 0.5))      rare terms count more
      k1     = how fast repeated terms saturate        (typical 1.2-2.0)
      b      = how much long documents are penalized   (0 = none, 1 = full; typical 0.75)
    """

    def __init__(self, docs, k1=1.5, b=0.75):
        self.ids = list(docs)
        self.k1, self.b = k1, b
        self.toks = {i: tokenize(t) for i, t in docs.items()}
        self.tf = {i: Counter(t) for i, t in self.toks.items()}
        self.N = len(docs)
        self.avgdl = sum(len(t) for t in self.toks.values()) / self.N
        df = Counter(w for t in self.toks.values() for w in set(t))
        self.df = df
        self.idf = {w: math.log(1 + (self.N - c + 0.5) / (c + 0.5)) for w, c in df.items()}

    def term_score(self, term, tf, dl):
        return self.idf.get(term, 0.0) * tf * (self.k1 + 1) / (tf + self.k1 * (1 - self.b + self.b * dl / self.avgdl))

    def scores(self, query):
        q = set(tokenize(query))
        return {i: sum(self.term_score(t, self.tf[i].get(t, 0), len(self.toks[i])) for t in q if t in self.tf[i])
                for i in self.ids}

    def rank(self, query):
        s = self.scores(query)
        return sorted(self.ids, key=lambda i: -s[i])


def part1(bm):
    banner("PART 1 — BM25 from scratch")
    print("1a) TF saturation: score contribution of one term (idf=1, average-length doc) as its count grows")
    row = []
    for tf in (1, 2, 3, 5, 10, 20, 50):
        w = tf * (bm.k1 + 1) / (tf + bm.k1)
        row.append(f"tf={tf}: {w:.2f}")
    print("    " + "   ".join(row))
    print(f"    ceiling = k1+1 = {bm.k1 + 1:.1f}. Plain TF-IDF would keep growing linearly: keyword stuffing doesn't win.\n")
    print("1b) Length normalization: the SAME term count in a short vs. long document (tf=2, idf=1)")
    for dl in (10, int(bm.avgdl), 100, 400):
        w = 2 * (bm.k1 + 1) / (2 + bm.k1 * (1 - bm.b + bm.b * dl / bm.avgdl))
        print(f"    doc length {dl:>4} tokens (avg {bm.avgdl:.0f}): {w:.2f}")
    print("    The same evidence is worth less in a long document (b=0.75).\n")
    print("1c) Rare terms dominate: IDF of tokens in this corpus")
    for term in ("err-4012", "err", "4012", "storage", "file", "account"):
        t = stem(term) if "-" not in term and not term.isdigit() else term
        print(f"    {term:<10} appears in {bm.df.get(t, 0):>2}/{bm.N} docs  ->  idf {bm.idf.get(t, float('nan')):.2f}")
    print("    'ERR-4012' is a single rare token: it alone pins down the right document — lexical search's superpower.")
    q = "ERR-4012"
    print(f"\n1d) BM25 top-3 for {q!r}: " + ", ".join(f"{i} ({bm.scores(q)[i]:.2f})" for i in bm.rank(q)[:3]))


# ---------------------------------------------------------------------------
# STAND-IN dense retriever ("SimDense") — see HONESTY NOTE at the top
# ---------------------------------------------------------------------------
CONCEPTS = [
    {"refund", "money", "back", "reimburse", "repay"},
    {"cancel", "cancelled", "cancelling", "cancellation"},
    {"annual", "yearly", "year", "annually"},
    {"subscription", "plan"},
    {"login", "credential", "password", "sign", "forgot", "forgotten", "log"},
    {"delete", "deleted", "remove", "removed", "erased", "erase", "trash", "discard", "accidentally"},
    {"recover", "restore", "restored", "recovered", "retrieve"},
    {"file", "document", "attachment"},
    {"protect", "protected", "encrypt", "encrypted", "encryption", "secure", "tls", "aes", "eavesdropping", "theft"},
    {"information", "data"},
    {"employee", "teammate", "colleague", "coworker", "staff", "quit", "leave", "leaves", "left"},
    {"account", "seat"},
    {"directory", "identity", "provider", "sso", "saml", "single", "company", "corporate"},
    {"authentication", "authenticator", "factor", "mfa", "2fa"},
    {"limit", "quota", "exceed", "exceeded", "throttle"},
    {"fix", "resolve", "retry", "solve"},
]
CONCEPT_OF = {stem(w): f"C{n}" for n, grp in enumerate(CONCEPTS) for w in grp}


class SimDense:
    """Bag of concepts (synonyms collapse) over idf weights; identifiers/numbers blurred (one shared "looks like a code" dimension + 4 coarse noise buckets)."""

    def __init__(self, docs):
        self.ids = list(docs)
        raw = {i: self._dims(t) for i, t in docs.items()}
        df = Counter(d for dims in raw.values() for d in set(dims))
        n = len(docs)
        self.idf = {d: math.log(1 + n / c) for d, c in df.items()}
        self.vec = {i: self._weigh(dims) for i, dims in raw.items()}

    @staticmethod
    def _dims(text):
        out = []
        for w in tokenize(text):
            if any(ch.isdigit() for ch in w):
                out += ["IDC", f"N{sum(map(ord, w)) % 4}"]          # an ID/number: "looks like a code", digits blurred
            else:
                out.append(CONCEPT_OF.get(w, w))
        return out

    def _weigh(self, dims):
        v = {d: c * self.idf.get(d, 1.0) for d, c in Counter(dims).items()}
        n = math.sqrt(sum(x * x for x in v.values())) or 1.0
        return {d: x / n for d, x in v.items()}

    def scores(self, query):
        q = self._weigh(self._dims(query))
        return {i: sum(x * self.vec[i].get(d, 0.0) for d, x in q.items()) for i in self.ids}

    def rank(self, query):
        s = self.scores(query)
        return sorted(self.ids, key=lambda i: -s[i])


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------
def metrics(rank_fn, queries=QUERIES):
    """Per type and overall: hit@1, hit@3, MRR. rank_fn(query) -> ranked doc ids."""
    by = defaultdict(lambda: [0, 0, 0.0, 0])
    for typ, q, gold in queries:
        r = rank_fn(q)
        pos = r.index(gold) + 1
        for key in (typ, "ALL"):
            m = by[key]
            m[0] += pos == 1
            m[1] += pos <= 3
            m[2] += 1 / pos
            m[3] += 1
    return {k: (m[0] / m[3], m[1] / m[3], m[2] / m[3]) for k, m in by.items()}


TYPES = ("id", "para", "keyword", "mixed", "ALL")


def print_metrics(rows):
    print(f"{'retriever':<28}" + "".join(f"{t:>14}" for t in TYPES))
    print(f"{'(hit@1 / MRR)':<28}" + "".join(f"{'':>14}" for _ in TYPES))
    for name, m in rows.items():
        print(f"{name:<28}" + "".join(f"{m[t][0]:>7.0%}/{m[t][2]:.2f}  " for t in TYPES))


# ---------------------------------------------------------------------------
# PART 2 — Lexical vs semantic
# ---------------------------------------------------------------------------
def part2(bm, sd):
    banner("PART 2 — Lexical (BM25) vs. 'semantic' (SimDense): each wins on different queries")
    print_metrics({"BM25": metrics(bm.rank), "SimDense (stand-in)": metrics(sd.rank)})
    print("\nQueries where the two disagree on the top-1 result:")
    for typ, q, gold in QUERIES:
        b, d = bm.rank(q)[0], sd.rank(q)[0]
        if (b == gold) != (d == gold):
            who = "BM25 right, dense wrong" if b == gold else "dense right, BM25 wrong"
            print(f"  [{typ:<7}] {q[:52]:<54} {who}")
    print("\nPattern: identifiers and error codes -> lexical; paraphrases -> semantic; natural keyword questions")
    print("-> both do well. A production system doesn't know in advance which kind of query it will get.")


# ---------------------------------------------------------------------------
# PART 3 — Fusion
# ---------------------------------------------------------------------------
def rrf(rank_lists, k=60):
    """Reciprocal Rank Fusion: score(d) = sum over lists of 1/(k + rank). Uses ranks only — no calibration."""
    score = defaultdict(float)
    for r in rank_lists:
        for pos, i in enumerate(r, 1):
            score[i] += 1.0 / (k + pos)
    return sorted(score, key=lambda i: -score[i])


def minmax(s):
    lo, hi = min(s.values()), max(s.values())
    return {i: (v - lo) / (hi - lo) if hi > lo else 0.0 for i, v in s.items()}


def weighted(bm, sd, q, alpha):
    """alpha * dense + (1-alpha) * bm25, each min-max normalized to [0,1] for THIS query."""
    b, d = minmax(bm.scores(q)), minmax(sd.scores(q))
    s = {i: alpha * d[i] + (1 - alpha) * b[i] for i in b}
    return sorted(s, key=lambda i: -s[i])


def naive_sum(bm, sd, q):
    b, d = bm.scores(q), sd.scores(q)
    s = {i: b[i] + d[i] for i in b}
    return sorted(s, key=lambda i: -s[i])


def part3(bm, sd):
    banner("PART 3 — Fusing two ranked lists")
    s = bm.scores("how many failed sign-in attempts lock an account")
    d = sd.scores("how many failed sign-in attempts lock an account")
    print(f"3a) Score scales differ: for one query BM25 scores span {min(s.values()):.2f}..{max(s.values()):.2f}, "
          f"dense cosine spans {min(d.values()):.2f}..{max(d.values()):.2f}.")
    print("    Adding raw scores lets the larger scale dominate; rank-based RRF ignores scales altogether.\n")
    rows = {
        "BM25 only": metrics(bm.rank),
        "dense only": metrics(sd.rank),
        "naive sum of raw scores": metrics(lambda q: naive_sum(bm, sd, q)),
        "weighted, alpha=0.5 (min-max)": metrics(lambda q: weighted(bm, sd, q, 0.5)),
        "RRF (k=60)": metrics(lambda q: rrf([bm.rank(q), sd.rank(q)])),
    }
    print("3b) Fusion strategies:")
    print_metrics(rows)

    print("\n3c) Weighted fusion: alpha sweep (0 = BM25 only, 1 = dense only), MRR over ALL 20 queries")
    sweep = {a / 10: metrics(lambda q, a=a / 10: weighted(bm, sd, q, a))["ALL"][2] for a in range(11)}
    print("    " + "  ".join(f"{a:.1f}:{m:.2f}" for a, m in sweep.items()))

    print("\n3d) The tuning trap — pick alpha on one half of the queries, evaluate on the other half:")
    odd = [x for i, x in enumerate(QUERIES) if i % 2]
    even = [x for i, x in enumerate(QUERIES) if not i % 2]
    for tune, test, name in ((odd, even, "tune on odd, test on even"), (even, odd, "tune on even, test on odd")):
        best = max((a / 10 for a in range(11)),
                   key=lambda a: (metrics(lambda q: weighted(bm, sd, q, a), tune)["ALL"][2], -abs(a - 0.5)))
        tuned_tr = metrics(lambda q: weighted(bm, sd, q, best), tune)["ALL"][2]
        tuned_te = metrics(lambda q: weighted(bm, sd, q, best), test)["ALL"][2]
        rrf_te = metrics(lambda q: rrf([bm.rank(q), sd.rank(q)]), test)["ALL"][2]
        half_te = metrics(lambda q: weighted(bm, sd, q, 0.5), test)["ALL"][2]
        print(f"    {name}: best alpha={best:.1f}  MRR train {tuned_tr:.2f} -> test {tuned_te:.2f}   "
              f"(alpha=0.5: {half_te:.2f}, RRF: {rrf_te:.2f})")
    print("\n3e) RRF's k: larger k flattens the influence of top ranks (60 is the common default)")
    for k in (1, 10, 60, 1000):
        print(f"    k={k:<5} MRR {metrics(lambda q, k=k: rrf([bm.rank(q), sd.rank(q)], k))['ALL'][2]:.2f}")
    print("\nWhy RRF is the usual default: no score calibration, no weights to overfit, robust when one retriever is")
    print("blind to a query. Weighted fusion can win when you have enough labeled queries to tune it honestly.")


# ---------------------------------------------------------------------------
# PART 4 — Reranking
# ---------------------------------------------------------------------------
class PairReranker:
    """
    STAND-IN for a cross-encoder: scores a (query, document) PAIR jointly. A real cross-encoder reads both texts
    token by token, so it can use synonyms AND exact strings AND word order at once. Here that is imitated with
    hand-written features: idf-weighted concept coverage, exact identifier match, proximity, early match.
    Every pair scored = one model call in production (counted in `calls`).
    CAUTION: I chose these features and weights by hand, so gains here illustrate the MECHANISM only.
    """

    def __init__(self, bm, sd, docs):
        self.bm, self.sd, self.docs, self.calls = bm, sd, docs, 0
        self.dims = {i: set(sd._dims(t)) for i, t in docs.items()}

    def score(self, query, doc_id):
        self.calls += 1
        q = [d for d in dict.fromkeys(self.sd._dims(query)) if d != "IDC" and not re.fullmatch(r"N\d", d)]
        total = sum(self.sd.idf.get(d, 1.0) for d in q) or 1.0
        cov = sum(self.sd.idf.get(d, 1.0) for d in q if d in self.dims[doc_id]) / total
        ids = [t for t in tokenize(query) if any(ch.isdigit() for ch in t)]
        exact = (sum(t in self.bm.toks[doc_id] for t in ids) / len(ids)) if ids else 0.0
        toks = self.bm.toks[doc_id]
        qt = set(tokenize(query))
        pos = [p for p, w in enumerate(toks) if w in qt]
        prox = 0.5
        if len(pos) >= 2:
            span = max(pos) - min(pos) + 1
            prox = 1 / (1 + max(0, span - len(pos)) / 5)
        early = 1.0 if any(w in qt for w in tokenize(self.docs[doc_id].split(".")[0])) else 0.0
        return 0.5 * cov + 0.3 * exact + 0.15 * prox + 0.05 * early

    def rerank(self, query, candidates):
        return sorted(candidates, key=lambda i: -self.score(query, i))


def part4(bm, sd):
    banner("PART 4 — Reranking: precision on top of recall")
    fused = lambda q: rrf([bm.rank(q), sd.rank(q)])
    rr = PairReranker(bm, sd, DOCS)
    print("4a) Candidate pool N (retrieve top-N by hybrid RRF, then rerank). hit@N is the CEILING for the reranker.")
    print(f"{'N':>4} {'hit@N (pool recall)':>20} {'hit@1 before':>14} {'hit@1 after rerank':>20} {'MRR after':>10} {'pairs/query':>12}")
    base = metrics(fused)["ALL"]
    for n in (1, 2, 3, 5, 10, 20):
        rr.calls = 0
        hit_n = 0
        after = {"h1": 0, "rr": 0.0}
        for typ, q, gold in QUERIES:
            pool = fused(q)[:n]
            hit_n += gold in pool
            r = rr.rerank(q, pool) + [i for i in fused(q) if i not in pool]
            after["h1"] += r[0] == gold
            after["rr"] += 1 / (r.index(gold) + 1)
        k = len(QUERIES)
        print(f"{n:>4} {hit_n / k:>20.0%} {base[0]:>14.0%} {after['h1'] / k:>20.0%} {after['rr'] / k:>10.2f} {rr.calls / k:>12.0f}")
    print("\n    Read it left to right: a bigger pool raises the ceiling (more chances to contain the answer) and the")
    print("    reranker can only choose among what is in the pool; pairs/query is the cost you pay for it.")

    print("\n4b) Which queries does the reranker fix or break (pool N=5)?")
    for typ, q, gold in QUERIES:
        before = fused(q).index(gold) + 1
        pool = fused(q)[:5]
        after = (rr.rerank(q, pool) + [i for i in fused(q) if i not in pool]).index(gold) + 1
        if before != after:
            print(f"    [{typ:<7}] {q[:50]:<52} rank {before} -> {after}  {'(better)' if after < before else '(WORSE)'}")

    print("\n4c) Latency bill — ILLUSTRATIVE per-pair costs; measure your own model and hardware:")
    print(f"{'candidates N':>13} {'cross-encoder, CPU (30 ms/pair)':>33} {'cross-encoder, GPU batched (5 ms/pair)':>40} {'LLM pointwise (600 ms/pair)':>29}")
    for n in (10, 20, 50, 100):
        print(f"{n:>13} {n * 0.030:>31.2f} s {n * 0.005:>38.2f} s {n * 0.6:>27.1f} s")
    print("    (sequential worst case; batching and parallelism cut wall-clock time, never the compute or cost.)")
    print("\nTypical production recipe: hybrid retrieval of 50-100 candidates (cheap, high recall) -> cross-encoder")
    print("rerank to top 5-10 (precise) -> LLM. Add the reranker only if the golden set shows 'right chunk retrieved")
    print("but ranked too low'; if the right chunk is NOT in the pool, fix retrieval or enlarge the pool instead.")


# ---------------------------------------------------------------------------
# PART 5 — Real embeddings (Ollama), optional LLM reranker
# ---------------------------------------------------------------------------
def http_json(path, payload=None, timeout=300):
    data = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(OLLAMA_URL + path, data, {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


EMBED_HINTS = ("embed", "bge", "minilm", "e5", "gte", "arctic")


class OllamaDense:
    def __init__(self, docs, model):
        self.ids, self.model = list(docs), model
        self.qp, dp = ("search_query: ", "search_document: ") if "nomic" in model else ("", "")
        self.vecs = dict(zip(self.ids, self._embed([dp + docs[i] for i in self.ids])))

    def _embed(self, texts):
        out = http_json("/api/embed", {"model": self.model, "input": texts})["embeddings"]
        return [[x / (math.sqrt(sum(y * y for y in v)) or 1.0) for x in v] for v in out]

    def scores(self, query):
        qv = self._embed([self.qp + query])[0]
        return {i: sum(a * b for a, b in zip(qv, v)) for i, v in self.vecs.items()}

    def rank(self, query):
        s = self.scores(query)
        return sorted(self.ids, key=lambda i: -s[i])


def llm_rerank(model, query, cands):
    """Pointwise LLM reranker: ask for a 0-10 relevance score per candidate (one call each)."""
    scored = []
    for i in cands:
        prompt = (f"Rate how well the passage answers the question, from 0 (irrelevant) to 10 (directly answers).\n"
                  f"Reply with only the number.\n\nQuestion: {query}\nPassage: {DOCS[i]}\nRating:")
        r = http_json("/api/generate", {"model": model, "prompt": prompt, "stream": False,
                                        "options": {"temperature": 0, "num_predict": 8}})
        m = re.search(r"\d+(?:\.\d+)?", re.sub(r"<think>.*?</think>", "", r.get("response", ""), flags=re.S))
        scored.append((float(m.group()) if m else 0.0, i))
    order = [i for _, i in sorted(scored, key=lambda x: -x[0])]   # stable: ties keep retrieval order
    return order


def part5(bm, model, rerank_model):
    banner(f"PART 5 — Real embeddings ('{model}') in the same pipeline")
    od = OllamaDense(DOCS, model)
    rows = {"BM25": metrics(bm.rank), f"dense ({model})": metrics(od.rank),
            "hybrid RRF (BM25 + real dense)": metrics(lambda q: rrf([bm.rank(q), od.rank(q)]))}
    print_metrics(rows)
    print("\nCompare with Part 2/3: does the real model also miss the identifier queries? Does it beat BM25 on")
    print("paraphrases? Does RRF recover the best of both? (20 queries: one query = 5 points.)")
    if not rerank_model:
        print("\n(Add --rerank-model <chat model> to try an LLM as a reranker; it makes ~100 model calls.)")
        return
    print(f"\nLLM reranking with '{rerank_model}' (pointwise, top-5 of the hybrid list):")
    hybrid = lambda q: rrf([bm.rank(q), od.rank(q)])
    t0 = time.time()
    cache = {}

    def reranked(q):
        if q not in cache:
            cache[q] = llm_rerank(rerank_model, q, hybrid(q)[:5]) + hybrid(q)[5:]
        return cache[q]
    m_after = metrics(reranked)
    dt = time.time() - t0
    print_metrics({"hybrid RRF": rows["hybrid RRF (BM25 + real dense)"], "hybrid + LLM rerank": m_after})
    print(f"\n{len(QUERIES) * 5} model calls, {dt:.0f} s total = {dt / len(QUERIES):.1f} s extra per query. Worth it only if "
          f"hit@1 improved enough to matter — and a small model can also make rankings WORSE; always measure.")


def main():
    ap = argparse.ArgumentParser(description="Hybrid search + reranking lab")
    ap.add_argument("--no-llm", action="store_true", help="skip Part 5 (Ollama)")
    ap.add_argument("--embed-model", help="Ollama embedding model for Part 5")
    ap.add_argument("--rerank-model", help="Ollama chat model to use as an LLM reranker in Part 5")
    args = ap.parse_args()

    bm, sd = BM25(DOCS), SimDense(DOCS)
    part1(bm)
    part2(bm, sd)
    part3(bm, sd)
    part4(bm, sd)

    if args.no_llm:
        return
    try:
        models = [m["name"] for m in http_json("/api/tags", timeout=5).get("models", [])]
    except (urllib.error.URLError, TimeoutError, OSError):
        print("\n[!] Ollama not reachable — skipping Part 5.")
        return
    emb = args.embed_model or next((m for m in models if any(h in m.lower() for h in EMBED_HINTS)), None)
    if not emb:
        print("\n[!] No embedding model installed — `ollama pull nomic-embed-text`, then re-run Part 5.")
        return
    try:
        part5(bm, emb, args.rerank_model)
    except (urllib.error.URLError, TimeoutError, OSError, KeyError, ValueError) as e:
        print(f"\n[!] Part 5 failed: {e}")


if __name__ == "__main__":
    main()
