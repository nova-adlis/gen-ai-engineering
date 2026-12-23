#!/usr/bin/env python3
"""
Lab W4-D2: Retrieval optimization — query rewriting, expansion, multi-query, HyDE, decomposition
=================================================================================================

OBJECTIVE
---------
The user's question is often the WORST possible search query: wrong vocabulary, too short, two questions
in one, or a follow-up that only makes sense with the chat history. Query transformations repair the query
BEFORE retrieval. Measure what each one fixes, what it costs, and when it makes things worse.

  Part 1  The problem        vocabulary mismatch, in numbers
  Part 2  Query expansion    add synonyms (static thesaurus): dev words vs. HELD-OUT words, and query drift
  Part 3  Multi-query + RRF  several phrasings, fused
  Part 4  HyDE               search with a hypothetical ANSWER; the good case and two failure cases
  Part 5  Decomposition and conversational condensation
  Part 6  When to rewrite    a confidence router: rewrite only when the first search looks weak; cost model
  Part 7  (Ollama, optional) the same techniques with a REAL model: accuracy, latency, tokens

WHAT YOU SHOULD LEARN
---------------------
* Rewriting trades extra calls (LLM + retrieval) for recall. It is a tool for specific failures, not a default.
* Expansion/multi-query/HyDE help when the question and the documents use different words — and can hurt
  exact-match queries (IDs, error codes, product names) through "query drift".
* HyDE writes an imagined answer; if the model lacks the knowledge, the imagined answer drifts.
* Multi-part questions need decomposition so that each part gets its own retrieval slots.
* Follow-up questions must be made standalone before retrieval ("And for Team?" retrieves nothing useful).
* Always evaluate a rewrite per question TYPE, with the cost, against the no-rewrite baseline.

HONESTY NOTE
------------
Parts 1-6 are OFFLINE and deterministic, so the "model" is replaced by stand-ins:
  * Expansion/multi-query use a small STATIC THESAURUS that I wrote from the 'dev' questions only. The
    'held-out' questions show what happens when the vocabulary is not covered (a real LLM generalizes better).
  * HyDE uses HAND-WRITTEN hypothetical answers, written the way a general-knowledge model would. They are
    probably better than a small local model's, so treat Part 4 as a demonstration of the MECHANISM.
  * Decomposition sub-questions and the 'standalone' follow-ups are hand-written (an upper bound).
  * The corpus is 30 short documents and the questions were chosen to show the effects: absolute numbers do
    not transfer to your data; the pattern (what helps which question type, what it costs) is the lesson.
Part 7 uses a real model, but I only tested its plumbing against a fake server, not your models.

USAGE
-----
    python3 retrieval_opt_lab.py --no-llm
    python3 retrieval_opt_lab.py                      # + Part 7 with the smallest installed chat model
    python3 retrieval_opt_lab.py --gen-model qwen2.5:7b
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
# Corpus: a small product knowledge base (documents are short on purpose)
# ---------------------------------------------------------------------------
DOCS = {
    "refund-annual": "Annual plans can be refunded pro rata within 30 days of renewal. Monthly plans are not refunded.",
    "cancel-process": "To cancel a subscription, open Billing, choose Cancel plan and confirm. Access continues until the end of the billing period.",
    "pw-reset": "Password reset: select Forgot password on the sign-in page. The emailed link expires after 1 hour.",
    "two-factor": "Two-factor authentication supports authenticator apps and hardware security keys. SMS codes are not supported.",
    "lockout": "After 5 failed sign-in attempts an account is locked for 15 minutes.",
    "trash": "Deleted files stay in the trash for 30 days and can be restored by the owner.",
    "versions": "Nimbus keeps up to 100 versions of each file. Older versions can be restored from the file history.",
    "encryption": "Data is encrypted in transit with TLS 1.3 and at rest with AES-256.",
    "sso": "Single sign-on uses SAML 2.0 with Okta, Entra ID and other identity providers. SCIM provisions users automatically.",
    "offboard": "When an employee leaves, an admin should suspend the seat and transfer file ownership to another user before deleting the account.",
    "storage-limit": "When an account reaches its storage quota, uploads are blocked until space is freed or storage is added.",
    "pricing-pro": "The Pro plan costs 12 dollars per user per month and includes 2 TB of storage.",
    "pricing-team": "The Team plan costs 20 dollars per user per month and includes 5 TB of storage and audit logs.",
    "pricing-extra": "Extra storage costs 5 dollars per 100 GB per month.",
    "rate-limit": "The API allows 600 requests per minute per token. Exceeding the limit returns error ERR-4290.",
    "err-4012": "ERR-4012 means the upload token expired. Sign out and back in, then retry the upload.",
    "err-5031": "ERR-5031 means a storage node is unavailable. Retry after a few minutes; no data is lost.",
    "backup": "Backups run every night and are kept for 35 days.",
    "offline": "The mobile app can open files marked available offline. Edits sync when the connection returns.",
    "region": "The data region is chosen at workspace creation and cannot be changed later.",
    "vault": "Vault is the Nimbus feature for legal holds. Vault items cannot be deleted by users.",
    "sharing": "Shared links can be set to expire and to require a password. Admins can disable external sharing.",
    "audit": "Audit logs record sign-ins, sharing and deletions. They are kept for 12 months on the Team plan.",
    "export": "Admins can export all workspace data as a ZIP archive from Settings, Export.",
    "trial": "The free trial lasts 14 days and requires no credit card.",
    "invoice": "Invoices are emailed on the billing date and can be downloaded as PDF from Billing.",
    "support-hours": "Support responds within 4 business hours on Team and within 1 business day on Pro.",
    "upgrade": "Upgrading from Pro to Team takes effect immediately. The price difference is charged pro rata.",
    "downgrade": "Downgrading takes effect at the next renewal.",
    "desktop-sync": "The desktop app syncs a chosen folder in the background and pauses when the battery is low.",
}

# Question types: vocab_dev / vocab_held (user words differ from the documents), exact (ids, keywords),
# multi (two or three aspects in one question), follow (needs chat history)
QUESTIONS = [
    # id, question, gold set, type
    ("v1", "How do I get my money back after cancelling my yearly plan?", {"refund-annual"}, "vocab_dev"),
    ("v2", "I lost my login secret, how do I regain entry?", {"pw-reset"}, "vocab_dev"),
    ("v3", "Can I undo the accidental removal of a document?", {"trash"}, "vocab_dev"),
    ("v4", "Is my information safe from eavesdropping?", {"encryption"}, "vocab_dev"),
    ("v5", "What do I do with a colleague's seat when they quit?", {"offboard"}, "vocab_dev"),
    ("h1", "What happens when we run out of space?", {"storage-limit"}, "vocab_held"),
    ("h2", "Can I use it on my phone when I have no signal?", {"offline"}, "vocab_held"),
    ("h3", "Who can log in through our corporate directory?", {"sso"}, "vocab_held"),
    ("h4", "How do I stop outsiders from opening what I send them?", {"sharing"}, "vocab_held"),
    ("h5", "Where do I get a copy of my past bills?", {"invoice"}, "vocab_held"),
    ("e1", "ERR-4012", {"err-4012"}, "exact"),
    ("e2", "What does ERR-5031 mean?", {"err-5031"}, "exact"),
    ("e3", "ERR-4290", {"rate-limit"}, "exact"),
    ("e4", "How long are backups kept?", {"backup"}, "exact"),
    ("e5", "How long is the free trial?", {"trial"}, "exact"),
    ("e6", "Can the data region be changed?", {"region"}, "exact"),
    ("e7", "Which login is used for single sign-on?", {"sso"}, "exact"),
    ("e8", "How do upgrades work for a seat on Team?", {"upgrade"}, "exact"),
    ("m1", "How long are deleted files kept, how many versions of a file are stored, and can I export my data?",
     {"trash", "versions", "export"}, "multi"),
    ("m2", "Which plan includes audit logs, how much does extra storage cost, and how fast does support respond?",
     {"pricing-team", "pricing-extra", "support-hours"}, "multi"),
    ("m3", "How long are backups kept, how are files encrypted, and what happens when I run out of storage?",
     {"backup", "encryption", "storage-limit"}, "multi"),
    ("m4", "Which sign-in protections exist: two-factor, lockout after failed attempts, and password reset?",
     {"two-factor", "lockout", "pw-reset"}, "multi"),
    ("m5", "Does support answer quickly on Pro, what do backups cover, and where are invoices downloaded?",
     {"support-hours", "backup", "invoice"}, "multi"),
]

# follow-up questions: (id, history question, follow-up, gold, hand-written standalone question)
FOLLOWUPS = [
    ("f1", "How much does the Pro plan cost?", "And what about Team?", {"pricing-team"},
     "How much does the Team plan cost?"),
    ("f2", "How long do deleted files stay in the trash?", "Can I restore them?", {"trash"},
     "Can I restore deleted files from the trash?"),
    ("f3", "What does ERR-4012 mean?", "How do I fix it?", {"err-4012"},
     "How do I fix ERR-4012, the expired upload token error?"),
]

# Static thesaurus written from the DEV questions only (v1..v5). h1..h5 and the rest are NOT covered on purpose.
THESAURUS = {
    "money": ["refund", "prorated"], "yearly": ["annual"], "lost": ["forgot", "reset"], "secret": ["password"],
    "login": ["sign-in", "password"], "regain": ["reset"], "entry": ["access"],
    "undo": ["restore"], "accidental": ["deleted"], "removal": ["deleted", "trash"], "document": ["file"],
    "eavesdropping": ["encrypted", "tls"], "information": ["data"], "safe": ["encrypted"],
    "colleague": ["employee", "teammate"], "quit": ["leaves"], "seat": ["user", "account"],
}

# HyDE: hypothetical answers written the way a general-knowledge model would answer WITHOUT seeing the documents
HYDE = {
    "v1": "Customers on an annual subscription can usually request a prorated refund shortly after renewal, "
          "but refunds are generally not available for monthly plans.",
    "v2": "If you forgot your password, use the reset link on the sign-in page. You will receive an email "
          "with a link that lets you choose a new password.",
    "v3": "Deleted files are usually kept in a trash or recycle bin for a limited time, so you can restore "
          "them before they are permanently removed.",
    "v4": "Your data is protected with encryption in transit using TLS and encryption at rest using AES-256.",
    "v5": "When an employee leaves, an administrator should transfer their files to another user and then "
          "deactivate or remove the account.",
    "h1": "When you reach your storage limit, new uploads are blocked until you delete files or buy more storage.",
    "h2": "Yes, the mobile app lets you mark files for offline use so you can open them without an internet "
          "connection, and changes sync later.",
    "h3": "Users can sign in with single sign-on (SSO) through your identity provider using SAML.",
    "h4": "You can protect shared links with a password and an expiry date, and administrators can disable "
          "external sharing.",
    "h5": "Past invoices can be downloaded as PDF files from the billing page of your account.",
}
# Two failure cases for HyDE (Part 4): a made-up answer about an ID, and generic knowledge about a private term
HYDE_BAD = {
    "e1": "ERR-4012 is a permissions error. The user does not have access to the folder, so check the folder "
          "permissions and the sharing settings and try again.",
    "e2": "ERR-5031 means the desktop client failed to sync a folder because the battery is low. Plug in the "
          "device and sync the folder again.",
}
JARGON_Q = ("j1", "What is Vault?", {"vault"})
JARGON_HYDE2 = ("A secure storage area where passwords, keys and sensitive files are kept with strong encryption "
                "and protected by a master password.")
JARGON_HYDE = ("A vault is a secure place where passwords, keys and sensitive files are stored with strong "
               "encryption and protected by a master password.")

# Hand-written sub-questions for the multi-part questions
SUBQ = {
    "m1": ["How long are deleted files kept?", "How many versions of a file are stored?", "Can I export my data?"],
    "m2": ["Which plan includes audit logs?", "How much does extra storage cost?", "How fast does support respond?"],
    "m3": ["How long are backups kept?", "How are files encrypted?", "What happens when I run out of storage?"],
    "m4": ["Which two-factor authentication methods are supported?", "What happens after failed sign-in attempts?",
           "How do I reset my password?"],
    "m5": ["How fast does support answer on Pro?", "How long are backups kept?", "Where are invoices downloaded?"],
}


# ---------------------------------------------------------------------------
# Text processing, BM25, fusion, metrics
# ---------------------------------------------------------------------------
STOP = set("a an the of to in on for and or is are was be it its this that with by at as from do does did i my me "
           "you your we our can will what when how who which if after about get have has any not no than then so "
           "their them they there into out up much many long".split())


def stem(w):
    for suf in ("ing", "ed", "es", "ly", "s"):
        if len(w) > len(suf) + 3 and w.endswith(suf):
            return w[: -len(suf)]
    return w


def tokenize(text):
    """Lowercase; hyphenated identifiers stay ONE token plus their parts (ERR-4012 -> err-4012, err, 4012)."""
    out = []
    for tok in re.findall(r"[a-z0-9]+(?:-[a-z0-9]+)*", text.lower()):
        parts = tok.split("-")
        out += ([tok] if len(parts) > 1 else []) + parts
    return [stem(w) for w in out if w not in STOP]


def banner(t):
    print("\n" + "=" * 78 + f"\n{t}\n" + "=" * 78)


class BM25:
    def __init__(self, docs, k1=1.5, b=0.75):
        self.ids, self.k1, self.b = list(docs), k1, b
        self.tf = {i: Counter(tokenize(t)) for i, t in docs.items()}
        self.dl = {i: sum(c.values()) for i, c in self.tf.items()}
        self.N = len(docs)
        self.avgdl = sum(self.dl.values()) / self.N
        df = Counter(w for c in self.tf.values() for w in c)
        self.idf = {w: math.log(1 + (self.N - n + 0.5) / (n + 0.5)) for w, n in df.items()}

    def scores(self, query):
        q = set(tokenize(query))
        out = {}
        for i in self.ids:
            s = 0.0
            for t in q:
                f = self.tf[i].get(t, 0)
                if f:
                    s += self.idf[t] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * self.dl[i] / self.avgdl))
            out[i] = s
        return out

    def rank(self, query):
        s = self.scores(query)
        return sorted(self.ids, key=lambda i: (-s[i], i))

    def top_score(self, query):
        return max(self.scores(query).values())


def rrf(rank_lists, k=60):
    score = defaultdict(float)
    for r in rank_lists:
        for pos, i in enumerate(r, 1):
            score[i] += 1.0 / (k + pos)
    return sorted(score, key=lambda i: (-score[i], i))


def ok_at(rank, gold, k=3):
    """Success: every gold document is within the top k."""
    return gold <= set(rank[:k])


def mrr(rank, gold):
    for pos, i in enumerate(rank, 1):
        if i in gold:
            return 1.0 / pos
    return 0.0


def pct(x, n):
    return f"{x}/{n}"


# ---------------------------------------------------------------------------
# Rewriters (offline stand-ins)
# ---------------------------------------------------------------------------
def synonyms_for(q):
    out = []
    for w in re.findall(r"[a-z']+", q.lower()):
        w = w.replace("'s", "")
        for cand in (w, stem(w)):
            if cand in THESAURUS:
                out += THESAURUS[cand]
                break
    return out


def expand(q):
    """Query expansion: ORIGINAL words + every synonym appended."""
    syn = synonyms_for(q)
    return q + " " + " ".join(syn) if syn else q


def multi_query(q, n=3):
    """Three phrasings: original; words replaced by their first synonym; synonyms only (a keyword-style query)."""
    syn = synonyms_for(q)
    if not syn:
        return [q]
    subst = []
    for w in re.findall(r"[A-Za-z0-9'\-]+", q):
        key = stem(w.lower().replace("'s", ""))
        subst.append(THESAURUS.get(w.lower(), THESAURUS.get(key, [w]))[0])
    return [q, " ".join(subst), " ".join(syn)][:n]


def is_id_like(q):
    return bool(re.search(r"\b[A-Za-z]{2,}-\d{2,}\b", q))


# ---------------------------------------------------------------------------
# Evaluation helpers
# ---------------------------------------------------------------------------
TYPES = ("vocab_dev", "vocab_held", "exact", "multi")


def evaluate(bm, strategy, items=None):
    """strategy(item) -> ranking. Returns {type: (successes@3, n, mean_mrr)}, plus overall."""
    items = items or QUESTIONS
    agg = defaultdict(lambda: [0, 0, 0.0])
    for it in items:
        qid, q, gold, typ = it[:4]
        r = strategy(it)
        a = agg[typ]
        a[0] += ok_at(r, gold)
        a[1] += 1
        a[2] += mrr(r, gold)
    return agg


def row(name, agg, types=TYPES, extra=""):
    cells = []
    for t in types:
        if t in agg:
            s, n, m = agg[t]
            cells.append(f"{pct(s, n):>5} ({m / n:.2f})")
        else:
            cells.append(f"{'—':>13}")
    return f"{name:<34}" + "  ".join(f"{c:>13}" for c in cells) + (f"   {extra}" if extra else "")


def header(types=TYPES, extra=""):
    labels = {"vocab_dev": "vocab(dev)", "vocab_held": "vocab(held-out)", "exact": "exact/plain", "multi": "multi-part",
              "follow": "follow-up"}
    print(f"{'strategy':<34}" + "  ".join(f"{labels[t]:>13}" for t in types) + (f"   {extra}" if extra else ""))
    print("  (cell = success@3 count (mean reciprocal rank of the first gold doc); success = ALL gold documents in the top 3)")


# ---------------------------------------------------------------------------
# PART 1
# ---------------------------------------------------------------------------
def part1(bm):
    banner("PART 1 — The problem: the question and the document use different words")
    print("Same BM25 index, raw user questions. Rank of the right document:\n")
    for qid in ("v1", "v3", "h1", "h2", "e1"):
        it = next(x for x in QUESTIONS if x[0] == qid)
        r = bm.rank(it[1])
        gold = next(iter(it[2]))
        sc = bm.scores(it[1])
        top = r[0]
        print(f"  {it[1]:<62} gold={gold:<14} rank {r.index(gold) + 1:>2}  (top-1 {top} {sc[top]:.2f}; gold {sc[gold]:.2f})")
    print("\nWhy: 'money back'/'yearly' share NO words with 'refunded'/'Annual'; 'phone'/'signal' share none with")
    print("'mobile app'/'connection'. A bag-of-words retriever has nothing to match (dense retrieval helps with")
    print("paraphrase but not with IDs — Week 3 Day 4). Query transformations try to move the QUERY toward the")
    print("documents' vocabulary instead of re-indexing the documents.\n")
    agg = evaluate(bm, lambda it: bm.rank(it[1]))
    header()
    print(row("R0 raw question (BM25)", agg))


# ---------------------------------------------------------------------------
# PART 2
# ---------------------------------------------------------------------------
def part2(bm):
    banner("PART 2 — Query expansion with a static thesaurus: helps where it has coverage, drifts elsewhere")
    ex = next(x for x in QUESTIONS if x[0] == "v1")[1]
    print(f"original : {ex}\nexpanded : {expand(ex)}\n")
    header()
    print(row("R0 raw", evaluate(bm, lambda it: bm.rank(it[1]))))
    print(row("R1 expansion (all questions)", evaluate(bm, lambda it: bm.rank(expand(it[1])))))
    print()
    print("Reading the table:")
    print("  vocab(dev)       the thesaurus was WRITTEN FROM these questions: optimistic, like testing on training data.")
    print("  vocab(held-out)  words the thesaurus has never seen: little or no gain. A static list does not generalize;")
    print("                   an LLM (or a domain synonym list maintained from search logs) covers more words.")
    print("\nQuery DRIFT: expansion adds words that also match OTHER documents. Questions whose gold document got WORSE:")
    shown = 0
    for it in QUESTIONS:
        raw, exp = bm.rank(it[1]), bm.rank(expand(it[1]))
        g = next(iter(it[2])) if len(it[2]) == 1 else None
        if g and exp.index(g) > raw.index(g):
            print(f"  {it[1]!r}\n     added {synonyms_for(it[1])}; gold {g!r}: rank {raw.index(g) + 1} -> {exp.index(g) + 1}; "
                  f"top-3 {raw[:3]} -> {exp[:3]}")
            shown += 1
    if not shown:
        print("  (none on this tiny set)")
    print("  'sign-in' and 'seat' are COMMON words in this corpus: adding them pulls in the password-reset and")
    print("  off-boarding documents. The question was already phrased in the documents' words (type exact/plain), so")
    print("  there was nothing to repair and expansion could only add noise. This is why you evaluate per question type.")


# ---------------------------------------------------------------------------
# PART 3
# ---------------------------------------------------------------------------
def part3(bm):
    banner("PART 3 — Multi-query: several phrasings, retrieve for each, fuse with RRF")
    ex = next(x for x in QUESTIONS if x[0] == "v3")[1]
    print(f"question: {ex}")
    for k, v in enumerate(multi_query(ex)):
        print(f"  variant {k}: {v!r:<70} top-3 {bm.rank(v)[:3]}")
    print()

    def mq(it):
        return rrf([bm.rank(v) for v in multi_query(it[1])])

    header()
    print(row("R0 raw", evaluate(bm, lambda it: bm.rank(it[1])), extra="1 retrieval"))
    print(row("R1 expansion (one query)", evaluate(bm, lambda it: bm.rank(expand(it[1]))), extra="1 retrieval"))
    print(row("R2 multi-query + RRF (3 queries)", evaluate(bm, mq), extra="3 retrievals"))
    print("\nMulti-query keeps each phrasing focused (no single long diluted query) and RRF rewards documents that")
    print("several phrasings agree on. It costs N retrievals (parallelizable) plus one LLM call to write the variants.")
    print("Here multi-query is WORSE than the single expanded query on vocab(dev) and loses one exact/plain question:")
    print("the raw phrasing votes for the wrong documents as strongly as each rewritten one, and the crude variants")
    print("(note 'deleted deleted') add drift. Multi-query pays off when the variants are DIVERSE and individually good,")
    print("or when you down-weight the original; it cannot repair a variant set that is mostly wrong.")


# ---------------------------------------------------------------------------
# PART 4
# ---------------------------------------------------------------------------
def part4(bm):
    banner("PART 4 — HyDE: search with a hypothetical ANSWER instead of the question")
    print("Idea: an answer 'looks like' the documents more than a question does. Ask a model to write a short")
    print("plausible answer (facts may be wrong), then retrieve with THAT text. The hypothetical document is never")
    print("shown to the user as fact; only its wording is used.\n")
    ex = next(x for x in QUESTIONS if x[0] == "h2")
    print(f"question     : {ex[1]}")
    print(f"hypothetical : {HYDE['h2']}")
    print(f"top-3 raw {bm.rank(ex[1])[:3]}  |  top-3 HyDE {bm.rank(HYDE['h2'])[:3]}\n")

    vocab = [x for x in QUESTIONS if x[3] in ("vocab_dev", "vocab_held")]
    header(types=("vocab_dev", "vocab_held"))
    print(row("R0 raw", evaluate(bm, lambda it: bm.rank(it[1]), items=vocab), types=("vocab_dev", "vocab_held")))
    print(row("R3 HyDE (hypothetical only)", evaluate(bm, lambda it: bm.rank(HYDE[it[0]]), items=vocab),
              types=("vocab_dev", "vocab_held")))
    print(row("R3b HyDE + original question", evaluate(bm, lambda it: bm.rank(it[1] + " " + HYDE[it[0]]), items=vocab),
              types=("vocab_dev", "vocab_held")))
    print("\n(Hypotheticals were written WITHOUT copying the documents' sentences but by someone who had read the KB:")
    print(" optimistic. A small local model writes weaker ones.)")

    print("\nFailure case 1 — an ID question. The model has no idea what the code means and invents an answer:")
    for qid, hyp in (("e1", HYDE_BAD["e1"]), ("e2", HYDE_BAD["e2"])):
        it = next(x for x in QUESTIONS if x[0] == qid)
        print(f"  question {it[1]!r}\n    hypothetical: {hyp}")
        for name, text in (("raw", it[1]), ("HyDE only", hyp), ("HyDE + question", it[1] + " " + hyp)):
            r = bm.rank(text)
            print(f"    {name:<16} top-3 {r[:3]}  gold {sorted(it[2])[0]!r} at rank {r.index(next(iter(it[2]))) + 1}")
    print("  The rare ID token is robust in BM25, so the gold document survives in lexical search — but the invented")
    print("  words ('folder', 'permissions', 'sync') pollute the rest of the list. In a DENSE retriever, where an ID")
    print("  token is only a small part of the vector, the invented story is expected to dominate (try it in Part 7 with")
    print("  an embedding model). Rule: skip HyDE for exact-match questions; the question already holds the best term.")

    print("\nFailure case 2 — a private term the model only knows in its public meaning:")
    jq = JARGON_Q
    print(f"  question: {jq[1]!r}   (in THIS product 'Vault' means legal holds)")
    for name, text in (("raw", jq[1]), ("HyDE (says 'vault')", JARGON_HYDE), ("HyDE (avoids the word)", JARGON_HYDE2)):
        r = bm.rank(text)
        print(f"    {name:<24} top-3 {r[:3]}  gold 'vault' at rank {r.index('vault') + 1}")
    print(f"    hypothetical: {JARGON_HYDE2}")
    print("  The model imagined a password vault. If it repeats the word 'vault' the gold survives (lexical luck) and the")
    print("  other slots fill with password/2FA documents; if it paraphrases the term, the gold is lost. HyDE inherits the")
    print("  model's world knowledge — and its gaps. Private jargon needs a glossary or the question's own words kept.")


# ---------------------------------------------------------------------------
# PART 5
# ---------------------------------------------------------------------------
def part5(bm):
    banner("PART 5 — Decomposition (multi-part questions) and conversational condensation (follow-ups)")
    print("5a) Multi-part questions: one query with three aspects spreads its words over three documents.\n")
    multi = [x for x in QUESTIONS if x[3] == "multi"]

    def decomp(it, per=1):
        lists = [bm.rank(s) for s in SUBQ[it[0]]]
        # take the top `per` result of each sub-question first (round robin), then the rest by RRF
        head = []
        for r in lists:
            for i in r[:per]:
                if i not in head:
                    head.append(i)
        rest = [i for i in rrf(lists) if i not in head]
        return head + rest

    header(types=("multi",))
    print(row("R0 raw (one query)", evaluate(bm, lambda it: bm.rank(it[1]), items=multi), types=("multi",), extra="1 retrieval"))
    print(row("R4 decomposition (3 sub-queries)", evaluate(bm, decomp, items=multi), types=("multi",), extra="3 retrievals"))
    print(f"\n  {'id':<4}{'raw':>6}{'decomp':>9}   gold documents missing from the top 3 after decomposition")
    for it in multi:
        r0, r4 = bm.rank(it[1]), decomp(it)
        miss = sorted(it[2] - set(r4[:3]))
        print(f"  {it[0]:<4}{'ok' if ok_at(r0, it[2]) else 'FAIL':>6}{'ok' if ok_at(r4, it[2]) else 'FAIL':>9}   {miss or ''}")
    print("  The FAIL that decomposition cannot fix is a VOCABULARY problem ('run out of storage' vs 'reaches its storage")
    print("  quota'): each sub-question still has to be good. Decomposition fixes slot competition, not vocabulary —")
    print("  combine it with expansion/HyDE per sub-question when both problems exist (cost multiplies).")
    print("\n  Sub-questions guarantee each aspect its own retrieval slot. Cost: one LLM call to split, N retrievals,")
    print("  a larger prompt, and a risk of splitting a question that was really ONE question. Use it when the")
    print("  question has several independent aspects; for dependent steps (multi-hop) see Week 6 (agents).")

    print("\n5b) Follow-up questions need chat history to mean anything.\n")
    print(f"  {'id':<3}{'follow-up':<26}{'raw':>10}{'history+follow-up':>20}{'standalone (rewrite)':>24}")
    tot = [0, 0, 0]
    for fid, prev, fol, gold, stand in FOLLOWUPS:
        outs = []
        for k, text in enumerate((fol, prev + " " + fol, stand)):
            r = bm.rank(text)
            outs.append(f"rank {min(r.index(g) for g in gold) + 1}")
            tot[k] += ok_at(r, gold, 1)
        print(f"  {fid:<3}{fol:<26}{outs[0]:>10}{outs[1]:>20}{outs[2]:>24}")
    print(f"  hit@1: raw {tot[0]}/3   history+follow-up {tot[1]}/3   standalone rewrite {tot[2]}/3")
    print("\n  'And what about Team?' on its own retrieves noise. Naive concatenation helps sometimes but drags the")
    print("  previous topic into the search (it can bury the NEW entity). A condensation step (LLM, ~1 short call) turns")
    print("  history + follow-up into ONE standalone question, which is also what you log and evaluate.")
    print("  Pitfalls: keep the last 2-4 turns only; never invent entities; keep the user's exact IDs unchanged.")


# ---------------------------------------------------------------------------
# PART 6
# ---------------------------------------------------------------------------
def part6(bm):
    banner("PART 6 — When to rewrite: route by confidence, and count the cost")
    types = ("vocab_dev", "vocab_held", "exact")
    items = [x for x in QUESTIONS if x[3] in types]
    print("Low first-pass scores mean the question and the documents barely overlap. The router rewrites ONLY then,")
    print("and never for ID-like questions.\n")
    print("threshold sweep (expansion applied when best raw BM25 score < T and the question has no ID):\n")
    print(f"  {'T':>5} {'rewritten':>10}  " + "  ".join(f"{t:>12}" for t in types) + "   all-success  exact MRR")
    best = None
    for T in (0, 2, 4, 6, 8, 10, 100):
        rewritten = [0]

        def routed(it, T=T):
            q = it[1]
            if not is_id_like(q) and bm.top_score(q) < T:
                rewritten[0] += 1
                return bm.rank(expand(q))
            return bm.rank(q)

        agg = evaluate(bm, routed, items=items)
        succ = sum(a[0] for a in agg.values())
        cells = "  ".join(f"{pct(agg[t][0], agg[t][1]):>12}" for t in types)
        print(f"  {T:>5} {rewritten[0]:>6}/{len(items):<3}  {cells}   {succ:>6}/{len(items):<5}  {agg['exact'][2] / agg['exact'][1]:>8.2f}")
        if best is None or succ > best[0]:
            best = (succ, T, rewritten[0], len(items))
    print(f"\n  T=0 never rewrites (= R0); T=100 rewrites every non-ID question (= R1). The smallest T with the best total")
    print(f"  is T={best[1]}: {best[0]}/{best[3]} correct while rewriting only {best[2]} of {best[3]} questions, and it leaves the")
    print("  well-phrased 'exact' questions alone (their MRR stays at 1.00 instead of dropping from drift).")
    print("  On a real system choose T from a labeled set, and re-check it when the corpus or model changes.")

    print("\nCost model (per user question; numbers are structure, not benchmarks):")
    print(f"  {'technique':<30}{'LLM calls':>10}{'retrievals':>12}{'extra prompt tokens':>22}  note")
    for name, llm, ret, tok, note in (
        ("R0 raw", 0, 1, "0", "baseline"),
        ("R1 expansion (LLM)", 1, 1, "~50 out", "1 sequential call before retrieval"),
        ("R2 multi-query (N=3)", 1, 3, "~80 out", "retrievals in parallel; fuse with RRF"),
        ("R3 HyDE", 1, 1, "~80-150 out", "generation is the slow part"),
        ("R4 decomposition (N=3)", 1, 3, "~60 out", "bigger context: N sets of chunks"),
        ("condense follow-up", 1, 1, "~30 out + history in", "needed for chat UIs"),
    ):
        print(f"  {name:<30}{llm:>10}{ret:>12}{tok:>22}  {note}")
    print("\n  Latency add-on ≈ rewrite generation time (tokens_out / tokens_per_second + prompt processing) + the slowest")
    print("  parallel retrieval. A 7B local model at ~30 tok/s writing 80 tokens ≈ 2.7 s: that is the price of HyDE.")
    print("  Use a SMALL fast model for rewriting; cache rewrites for repeated questions.")


# ---------------------------------------------------------------------------
# PART 7 — real model (optional)
# ---------------------------------------------------------------------------
def http_json(path, payload=None, timeout=300):
    data = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(OLLAMA_URL + path, data, {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


EMBED_HINTS = ("embed", "bge", "minilm", "e5", "gte", "arctic")

LIST_SCHEMA = {"type": "object", "required": ["items"], "additionalProperties": False,
               "properties": {"items": {"type": "array", "items": {"type": "string"}, "maxItems": 4}}}


class LLM:
    def __init__(self, model):
        self.model, self.calls, self.secs, self.tokens = model, 0, 0.0, 0

    def gen(self, prompt, schema=None, max_tokens=120):
        t0 = time.time()
        payload = {"model": self.model, "prompt": prompt, "stream": False,
                   "options": {"temperature": 0, "num_predict": max_tokens}}
        if schema:
            payload["format"] = schema
        r = http_json("/api/generate", payload)
        self.calls += 1
        self.secs += time.time() - t0
        self.tokens += int(r.get("eval_count", 0) or 0)
        return (r.get("response") or "").strip()

    def items(self, prompt, n):
        raw = self.gen(prompt, LIST_SCHEMA, 160)
        try:
            out = [s for s in json.loads(raw).get("items", []) if isinstance(s, str) and s.strip()]
        except (json.JSONDecodeError, AttributeError):
            out = []
        return out[:n]


def llm_rewrite(llm, q):
    return llm.gen("Rewrite the search query so it uses the words a product documentation page would use. Keep every "
                   "ID, error code and product name exactly as written. Reply with the rewritten query only.\n\n"
                   f"Query: {q}", max_tokens=60) or q


def llm_multi(llm, q):
    return llm.items("Write 3 different phrasings of this search query using words a documentation page might use. "
                     'Keep IDs, error codes and product names exactly. Reply as JSON {"items": [...]}.\n\n'
                     f"Query: {q}", 3)


def llm_hyde(llm, q):
    return llm.gen("Write a short (1-2 sentence) plausible answer to the question as it might appear in product "
                   "documentation. Do not mention that you are guessing.\n\n" f"Question: {q}", max_tokens=90) or q


def llm_split(llm, q):
    return llm.items("Split the question into independent sub-questions, one per aspect (at most 4). If it asks only one "
                     'thing, return it unchanged. Reply as JSON {"items": [...]}.\n\n' f"Question: {q}", 4) or [q]


def llm_condense(llm, prev, fol):
    return llm.gen("Rewrite the follow-up as ONE standalone question using the earlier question for context. Do not "
                   "add facts. Reply with the question only.\n\n"
                   f"Earlier question: {prev}\nFollow-up: {fol}", max_tokens=60) or fol


def part7(bm, model):
    banner(f"PART 7 — The same techniques with a real model ('{model}')")
    llm = LLM(model)
    print("Each technique is run with the real model on the same questions and scored with the same BM25 index.\n")
    cache = {}

    def run(name, fn, items):
        before = (llm.calls, llm.secs, llm.tokens)
        agg = evaluate(bm, fn, items=items)
        dc, ds, dt = llm.calls - before[0], llm.secs - before[1], llm.tokens - before[2]
        return agg, f"{dc} LLM calls, {ds / max(1, len(items)):.1f} s/question, {dt / max(1, len(items)):.0f} tok/question"

    main_items = [x for x in QUESTIONS if x[3] != "multi"]
    header(types=("vocab_dev", "vocab_held", "exact"))
    base, _ = run("R0", lambda it: bm.rank(it[1]), main_items)
    print(row("R0 raw", base, types=("vocab_dev", "vocab_held", "exact")))
    for name, fn in (
        ("L1 LLM rewrite", lambda it: bm.rank(llm_rewrite(llm, it[1]))),
        ("L2 LLM multi-query + RRF", lambda it: rrf([bm.rank(it[1])] + [bm.rank(v) for v in llm_multi(llm, it[1])])),
        ("L3 LLM HyDE + question", lambda it: bm.rank(it[1] + " " + llm_hyde(llm, it[1]))),
    ):
        agg, cost = run(name, fn, main_items)
        print(row(name, agg, types=("vocab_dev", "vocab_held", "exact"), extra=cost))

    print()
    multi = [x for x in QUESTIONS if x[3] == "multi"]
    header(types=("multi",))
    print(row("R0 raw", evaluate(bm, lambda it: bm.rank(it[1]), items=multi), types=("multi",)))

    def l4(it):
        subs = llm_split(llm, it[1])
        lists = [bm.rank(s) for s in subs]
        head = []
        for r in lists:
            head += [i for i in r[:1] if i not in head]
        return head + [i for i in rrf(lists) if i not in head]

    agg, cost = run("L4", l4, multi)
    print(row("L4 LLM decomposition", agg, types=("multi",), extra=cost))

    print("\nFollow-ups (hit@1 over 3 questions):")
    before = (llm.calls, llm.secs)
    hits = 0
    for fid, prev, fol, gold, stand in FOLLOWUPS:
        c = llm_condense(llm, prev, fol)
        r = bm.rank(c)
        hits += ok_at(r, gold, 1)
        print(f"  {fol!r:<28} -> {c!r}  [{'ok' if ok_at(r, gold, 1) else 'MISS'}]")
    print(f"  condensed hit@1: {hits}/3   ({llm.calls - before[0]} calls, {(llm.secs - before[1]) / 3:.1f} s each)")

    print("\nCompare with Parts 2-5. Questions to answer from YOUR numbers: did the real model cover the held-out")
    print("vocabulary the thesaurus missed? Did any technique make 'exact' worse? What did it cost per question?")
    print("A technique that is not clearly better per question type, at a cost you accept, stays switched off.")


def main():
    ap = argparse.ArgumentParser(description="Retrieval optimization lab")
    ap.add_argument("--no-llm", action="store_true", help="skip Part 7 (Ollama)")
    ap.add_argument("--gen-model", help="Ollama chat model for Part 7")
    args = ap.parse_args()

    bm = BM25(DOCS)
    part1(bm)
    part2(bm)
    part3(bm)
    part4(bm)
    part5(bm)
    part6(bm)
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
        part7(bm, model)
    except (urllib.error.URLError, TimeoutError, OSError, KeyError, ValueError) as e:
        print(f"\n[!] Part 7 failed: {e}")


if __name__ == "__main__":
    main()
