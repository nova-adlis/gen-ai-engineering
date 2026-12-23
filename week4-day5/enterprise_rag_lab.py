#!/usr/bin/env python3
"""
Lab W4-D5: Enterprise search and production RAG
===============================================

OBJECTIVE
---------
A demo RAG app searches one folder for one user. A production service searches many systems for many users who may
not read the same documents, must stay fresh, answer fast and be changed without breaking. Measure the main design
decisions with small simulations and one real retrieval experiment.

  Part 1  Connectors and freshness   full crawl vs. incremental vs. webhooks; deletions (tombstones)
  Part 2  Permission-aware search    no filter / post-filter / pre-filter / broken group nesting; ACL sync lag
  Part 3  Caching                    response cache keys, TTL and invalidation: leaks and stale answers
  Part 4  Latency budget             sequential vs. parallel, timeouts and fallbacks, fan-out tails, caching
  Part 5  Index versions and gates   a change that helps one slice and hurts another: per-slice release gate
  Part 6  Operating the service      mining failed queries for content gaps
  Part 7  Capacity and cost          Little's law, cache hit rate, cost per 1,000 queries
  Part 8  (Ollama, optional)         measure real generation latency on your Mac against the budget

WHAT YOU SHOULD LEARN
---------------------
* Freshness is a design choice with a price: full re-crawls are simple but wasteful and slow; change feeds and webhooks
  are fast but need reconciliation, and DELETIONS need explicit handling or deleted content stays searchable.
* Access control belongs INSIDE retrieval (filter before ranking, with transitive group expansion). Post-filtering
  starves results, and any cache, count or snippet that ignores the user's permissions leaks.
* Permission data is itself stale: the sync interval is an exposure window.
* Tail latency (p95/p99), not the average, defines the user experience; parallelism, timeouts, fallbacks and caches
  shape the tail, and fan-out across sources makes it worse.
* Every index or model change needs a per-slice gate on a golden set; an overall average hides regressions.
* The query log is a content-gap detector.

HONESTY NOTE
------------
Everything here is SYNTHETIC and small. Parts 1, 3, 4, 6 and 7 are SIMULATIONS or models whose rates, latencies and
prices I chose (placeholders; replace them with your traces and price sheet). Part 2 and Part 5 run real BM25
retrieval, but on a 26-document and a 16-document toy corpus. Retrieval 'answers' are lists of documents, not LLM text.
The numbers show the shape of each trade-off, not benchmarks. Part 8 is the only part that uses a real model; I tested
only its plumbing, with an in-process stand-in for the HTTP call.

USAGE
-----
    python3 enterprise_rag_lab.py --no-llm
    python3 enterprise_rag_lab.py                    # + Part 8 (smallest installed chat model)
    python3 enterprise_rag_lab.py --gen-model qwen2.5:7b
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
# Corpus with access-control lists. acl = groups allowed to read the document.
# ---------------------------------------------------------------------------
DOCS = [
    ("w01", "Compensation philosophy: how salary is decided. Salary ranges depend on level and location. Ask HR for details.", ["all-staff"]),
    ("h01", "Salary bands by level: salary band L4, salary band L5, salary band L6. Salary review each April. Confidential salary data.", ["hr"]),
    ("h02", "Performance review calibration: ratings distribution, calibration meeting notes, promotion cases. Confidential.", ["hr", "managers"]),
    ("w02", "Performance review process: self review, manager review, feedback cycle. How performance reviews work for all employees.", ["all-staff"]),
    ("e01", "Incident runbook: sev1 incident paging, database failover steps, escalation path for a production incident.", ["eng"]),
    ("w03", "Incident communication policy: status page updates, who informs customers during an incident.", ["all-staff"]),
    ("e02", "Deploy pipeline: production deploy steps, canary, rollback procedure, deploy freeze exceptions.", ["eng"]),
    ("w04", "Release calendar: release dates and deploy freezes around holidays.", ["all-staff"]),
    ("f01", "FY27 budget forecast: department budget, headcount spend, forecast by quarter. Confidential budget figures.", ["finance"]),
    ("w05", "Budget requests: how to submit a budget request and who approves it.", ["all-staff"]),
    ("m01", "Headcount planning workbook: open roles, headcount targets, hiring plan, backfill approvals.", ["managers"]),
    ("w06", "Hiring process: interview stages, offer approvals, recruiter contacts.", ["all-staff"]),
    ("w07", "VPN setup guide: install the VPN client, sign in with single sign-on, troubleshoot the VPN connection.", ["all-staff"]),
    ("c01", "Contractor VPN access: contractors request VPN access through their sponsor, access expires after 90 days.", ["contractors", "eng"]),
    ("w08", "Expense policy: submit expenses within 30 days, receipts required, travel and meals limits.", ["all-staff"]),
    ("w09", "Onboarding checklist: accounts, laptop, badge, security training in the first week.", ["all-staff"]),
    ("e03", "Engineering onboarding: repository access, local setup, on-call shadowing, laptop configuration.", ["eng"]),
    ("s01", "Key account escalation playbook: executive sponsor, escalation timeline, renewal risk, discount authority.", ["sales"]),
    ("w10", "Support escalation levels: tier 1, tier 2, tier 3 and when to escalate a customer issue.", ["all-staff"]),
    ("t01", "PLAT-4412 database failover test failed on replica lag; owner platform team.", ["platform"]),
    ("w11", "Security training: annual security awareness training, phishing reports, password manager.", ["all-staff"]),
    ("e04", "Security incident response: containment, forensic steps, legal notification. Engineering only.", ["eng"]),
    ("w12", "Customer incident FAQ: what customers see during an incident and how incident updates reach them.", ["all-staff"]),
    ("w13", "Status page guide: incident history and how to subscribe to incident updates.", ["all-staff"]),
    ("w14", "Security FAQ for employees: how to report a security issue and who the security contacts are.", ["all-staff"]),
    ("e05", "Production incident review template: incident timeline, incident impact, production incident follow-ups.", ["eng"]),
]
TEXT = {d: t for d, t, _ in DOCS}
ACL = {d: set(a) for d, _, a in DOCS}

QUERIES = [  # (query, topic documents)
    ("what are the salary bands", ["h01", "w01"]),
    ("how are performance reviews calibrated", ["h02", "w02"]),
    ("what is the incident escalation path", ["e01", "w03"]),
    ("how do I roll back a production deploy", ["e02", "w04"]),
    ("what is the budget forecast", ["f01", "w05"]),
    ("headcount hiring plan", ["m01", "w06"]),
    ("how do I set up the VPN", ["w07", "c01"]),
    ("expense receipts limits", ["w08"]),
    ("onboarding laptop access", ["w09", "e03"]),
    ("how do I escalate a key account renewal", ["s01", "w10"]),
    ("database failover", ["e01", "t01"]),
    ("security training and incident response", ["w11", "e04"]),
    ("who approves a budget request", ["w05", "f01"]),
    ("production incident paging", ["e01", "w03"]),
    ("incident", ["e01", "e04", "e05", "w03", "w12", "w13"]),
    ("security", ["w11", "e04", "w14"]),
    ("production incident", ["e01", "e05", "w03", "w12", "w13"]),
]

USERS = {"alice": ["platform", "managers"], "bob": ["eng"], "carol": ["sales"], "dave": ["hr", "managers"],
         "erin": ["finance"], "frank": ["contractors"], "gina": ["sales", "managers"], "hank": ["eng", "contractors"]}
PARENTS = {"platform": ["eng"], "eng": ["all-staff"], "sales": ["all-staff"], "hr": ["all-staff"],
           "finance": ["all-staff"], "managers": ["all-staff"], "contractors": []}   # member of X is also member of parents


def effective_groups(user, nested=True):
    seen, todo = set(), list(USERS[user])
    while todo:
        g = todo.pop()
        if g in seen:
            continue
        seen.add(g)
        if nested:
            todo += PARENTS.get(g, [])
    return seen


def can_read(user, doc, nested=True):
    return bool(ACL[doc] & effective_groups(user, nested))


# ---------------------------------------------------------------------------
# Text utilities and BM25 (tokenizer is a parameter so Part 5 can change it)
# ---------------------------------------------------------------------------
STOP = set("a an the of to in on for and or is are was be it its this that with by at as from do does did who whom what "
           "which how when where can will if about not no than then so their them they there into out up i my we our "
           "you your me".split())


def tok_basic(text):
    return [w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in STOP and (len(w) > 1 or w.isdigit())]


def banner(t):
    print("\n" + "=" * 78 + f"\n{t}\n" + "=" * 78)


class BM25:
    def __init__(self, docs, tokenizer=tok_basic, k1=1.5, b=0.75):
        self.tok, self.k1, self.b, self.ids = tokenizer, k1, b, list(docs)
        self.tf = {i: Counter(tokenizer(t)) for i, t in docs.items()}
        self.dl = {i: sum(c.values()) for i, c in self.tf.items()}
        self.avgdl = sum(self.dl.values()) / len(docs)
        df = Counter(w for c in self.tf.values() for w in c)
        n = len(docs)
        self.idf = {w: math.log(1 + (n - c + 0.5) / (c + 0.5)) for w, c in df.items()}

    def scores(self, query):
        s = {}
        for i in self.ids:
            v = 0.0
            for t in set(self.tok(query)):
                f = self.tf[i].get(t, 0)
                if f:
                    v += self.idf[t] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * self.dl[i] / self.avgdl))
            s[i] = v
        return s

    def rank(self, query, allowed=None):
        s = self.scores(query)
        ids = [i for i in self.ids if s[i] > 0 and (allowed is None or i in allowed)]
        return sorted(ids, key=lambda i: (-s[i], i))


BM = BM25(TEXT)


def search(user, query, mode, k=3):
    """Returns doc ids. Modes differ in WHERE the permission check happens."""
    if mode == "none":
        return BM.rank(query)[:k]
    if mode == "post3":                      # filter AFTER taking top k
        return [d for d in BM.rank(query)[:k] if can_read(user, d)]
    if mode == "post20":                     # over-fetch, filter, trim
        return [d for d in BM.rank(query)[:20] if can_read(user, d)][:k]
    if mode == "pre":                        # filter inside the index, before ranking
        allowed = {d for d in TEXT if can_read(user, d)}
        return BM.rank(query, allowed)[:k]
    if mode == "pre-flat":                   # same, but group nesting forgotten (a common bug)
        allowed = {d for d in TEXT if can_read(user, d, nested=False)}
        return BM.rank(query, allowed)[:k]
    raise ValueError(mode)


def pct(xs, q):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(q * len(xs)))]


# ---------------------------------------------------------------------------
# PART 1 — connectors and freshness (simulation)
# ---------------------------------------------------------------------------
def part1():
    banner("PART 1 — Keeping the index fresh: crawl vs. change feed vs. webhooks (SIMULATION, 7 days, 2,000 documents)")
    rng = random.Random(5)
    N, H = 2000, 24 * 7
    mods = sorted(rng.uniform(0, H) for _ in range(round(N * 0.0025 * H)))       # 0.25% of documents change per hour
    dels = sorted(rng.uniform(0, H) for _ in range(round(N * 0.0003 * H)))       # 0.03% are deleted per hour
    print(f"Events in {H} hours: {len(mods)} modifications, {len(dels)} deletions (rates are my assumptions).\n")

    def delay_to_next(t, interval):
        nxt = math.ceil(t / interval) * interval
        return nxt - t

    print(f"{'strategy':<44}{'mean delay h':>13}{'p95 delay h':>12}{'p99 delay h':>12}{'fetches/day':>13}{'zombies left':>14}")
    rows = []
    # (a) full crawl, every 24 h, fetch everything, never notices deletions (a classic bug)
    d = [delay_to_next(t, 24) for t in mods]
    rows.append(("full crawl every 24 h, no delete handling", d, N, len(dels)))
    # (b) full crawl every 24 h that diffs the listing (deletions detected)
    rows.append(("full crawl every 24 h + listing diff", d, N, 0))
    # (c) incremental (change feed), every 24 h: fetch only changed documents + deletion events
    rows.append(("incremental feed every 24 h", d, len(mods) / 7, 0))
    # (d) incremental every hour
    d1 = [delay_to_next(t, 1) for t in mods]
    rows.append(("incremental feed every 1 h", d1, len(mods) / 7, 0))
    # (e) webhooks (2% lost) + nightly reconciliation (list ids and versions, fetch only what is missing)
    dw = []
    for t in mods:
        dw.append(0.02 if rng.random() > 0.02 else delay_to_next(t, 24))     # ~1 minute vs. next reconciliation
    rows.append(("webhooks (2% lost) + nightly reconciliation", dw, len(mods) / 7 + 0.02 * len(mods) / 7, 0))
    for name, delays, fetch, zombies in rows:
        print(f"{name:<44}{sum(delays) / len(delays):>13.1f}{pct(delays, 0.95):>12.1f}{pct(delays, 0.99):>12.1f}{fetch:>13.0f}{zombies:>14}")
    print("\n'zombies left' = deleted documents still searchable after 7 days. Without delete handling every deletion stays")
    print("searchable (an access-control and compliance problem, not only a quality problem).")
    print("A nightly reconciliation (compare ids and versions, no content fetch) repairs lost webhooks and deletions cheaply.")
    print("Full crawls refetch every document each run; the incremental feed fetches only what changed, but needs a")
    print("persisted change token and a fallback full resync when the token expires or the connector is upgraded.")


# ---------------------------------------------------------------------------
# PART 2 — permission-aware retrieval
# ---------------------------------------------------------------------------
def part2():
    banner("PART 2 — Permission-aware retrieval (real BM25, 26 documents, 8 users x 17 queries = 136 requests, k=3)")
    pairs = [(u, q, rel) for u in USERS for q, rel in QUERIES]
    print(f"{'mode':<34}{'leaked docs':>12}{'req. with leak':>16}{'avg results':>13}{'recall (accessible)':>21}")
    for mode, label in (("none", "no permission check"), ("post3", "post-filter the top 3"),
                        ("post20", "post-filter the top 20, keep 3"), ("pre", "pre-filter (inside the index)"),
                        ("pre-flat", "pre-filter, group nesting forgotten")):
        leaks = leak_req = results = 0
        rec = []
        for u, q, rel in pairs:
            res = search(u, q, mode)
            bad = [d for d in res if not can_read(u, d)]
            leaks += len(bad)
            leak_req += bool(bad)
            results += len(res)
            acc = [d for d in rel if can_read(u, d)]
            if acc:
                rec.append(len(set(res) & set(acc)) / min(3, len(acc)))
        print(f"{label:<34}{leaks:>12}{leak_req:>16}{results / len(pairs):>13.2f}{sum(rec) / len(rec):>21.2f}")
    # count leak
    cl = 0
    for u, q, rel in pairs:
        total = len(BM.rank(q))
        mine = len([d for d in BM.rank(q) if can_read(u, d)])
        cl += total != mine
    print(f"\nCount leak: if the UI shows 'N results' from the unfiltered index, N differs from what the user may read in "
          f"{cl}/{len(pairs)} requests (it reveals that documents exist).")
    print("Examples (what the first line of each result list shows):")
    for u, q in (("bob", "what are the salary bands"), ("carol", "what is the incident escalation path"), ("frank", "how do I set up the VPN")):
        print(f"  {u:<6} {q!r}\n         none: {search(u, q, 'none')}  post3: {search(u, q, 'post3')}  pre: {search(u, q, 'pre')}")

    print("\nPermission data goes stale. A user is removed from a group; the index copy of the ACL is refreshed every T hours.")
    print("Simulated: 300 revocations, the user keeps querying the formerly readable documents at 6 queries/day.\n")
    rng = random.Random(21)
    print(f"{'ACL sync interval':<22}{'exposure window (h)':>20}{'leaked queries /100 revocations':>34}{'live check (by design)':>26}")
    for label, T in (("event-driven (~0)", 0.01), ("5 minutes", 5 / 60), ("1 hour", 1), ("6 hours", 6), ("24 hours", 24)):
        win, leaked = [], 0
        for _ in range(300):
            w = rng.uniform(0, T)                  # revocation happens at a random point inside the sync interval
            win.append(T - w)                      # time until the next sync removes the stale ACL
            n = 0
            t = rng.expovariate(6 / 24)
            while t < T - w:
                n += 1
                t += rng.expovariate(6 / 24)
            leaked += n
        print(f"{label:<22}{sum(win) / len(win):>20.2f}{leaked / 3:>34.1f}{0.0:>26.1f}")
    print("\n'Live source check' = for the top-k results, ask the source system 'may this user read this document now?' before")
    print("showing text or sending it to the LLM. It closes the window at the cost of a call per candidate and a dependency")
    print("on the source's availability. Choose per sensitivity: HR and legal sources need it; a public wiki does not.")


# ---------------------------------------------------------------------------
# PART 3 — caching
# ---------------------------------------------------------------------------
def part3():
    banner("PART 3 — Response caching: hit rate vs. leaks vs. stale answers (SIMULATION on real search results, 600 requests)")
    rng = random.Random(9)
    qs = [q for q, _ in QUERIES]
    weights = [1 / (i + 1) for i in range(len(qs))]               # a few popular questions
    users = list(USERS)
    R = 600
    upd = defaultdict(list)                                        # request index -> documents updated before it
    for _ in range(40):
        upd[rng.randrange(R)].append(rng.choice(list(TEXT)))
    stream = [(rng.choice(users), rng.choices(qs, weights)[0]) for _ in range(R)]

    def run(keyfn, ttl=None, invalidate=False):
        ver = defaultdict(int)
        cache = {}
        hits = leaks = stale = 0
        for i, (u, q) in enumerate(stream):
            for d in upd.get(i, []):
                ver[d] += 1
                if invalidate:
                    for key in [k_ for k_, (ans, _) in cache.items() if any(x == d for x, _ in ans)]:
                        del cache[key]
            key = keyfn(u, q)
            ent = cache.get(key)
            if ent and (ttl is None or i - ent[1] < ttl):
                hits += 1
                ans = ent[0]
                leaks += any(not can_read(u, d) for d, _ in ans)
                stale += any(v < ver[d] for d, v in ans)
            else:
                ans = tuple((d, ver[d]) for d in search(u, q, "pre"))
                cache[key] = (ans, i)
        return hits, leaks, stale

    scope = lambda u: tuple(sorted(effective_groups(u)))
    print(f"{'cache design':<46}{'hit rate':>9}{'leaks':>7}{'stale':>7}")
    for label, args in (("A  key = query", (lambda u, q: q, None, False)),
                        ("B  key = (query, user's permission scope)", (lambda u, q: (q, scope(u)), None, False)),
                        ("C  B + TTL of 100 requests", (lambda u, q: (q, scope(u)), 100, False)),
                        ("D  B + invalidate entries when a cited doc changes", (lambda u, q: (q, scope(u)), None, True)),
                        ("E  no cache", (lambda u, q: object(), None, False))):
        h, l, s = run(*args)
        print(f"{label:<46}{h / R:>9.2f}{l:>7}{s:>7}")
    print("\n'leaks' = cached answers served to a user who may not read one of the cited documents; 'stale' = cached answers that cite an")
    print("older version of a document that has since changed. Design A is the fastest and the worst. The permission scope must be")
    print("part of the key (or the cache must store only data that is safe for everyone); freshness needs a TTL or, better,")
    print("invalidation by document id. A semantic (embedding-similarity) cache has the same problem: similar questions from")
    print("users with different permissions must not share an answer.")


# ---------------------------------------------------------------------------
# PART 4 — latency budget (simulation)
# ---------------------------------------------------------------------------
STAGES = {  # median ms, log-sigma (my assumptions; replace with your traces)
    "acl": (8, 0.4), "embed": (25, 0.3), "dense": (60, 0.6), "bm25": (45, 0.5), "fuse": (2, 0.2),
    "rerank": (120, 0.7), "ttft": (450, 0.5), "gen": (1400, 0.4),
}


def part4():
    banner("PART 4 — Latency budget (SIMULATION: 20,000 requests, stage latencies are lognormal with assumed medians)")
    rng = random.Random(3)

    def s(name):
        m, sg = STAGES[name]
        return rng.lognormvariate(math.log(m), sg)

    def request(mode):
        if mode == "cache30" and rng.random() < 0.30:
            return 15.0, 15.0, 15.0                            # answered from cache
        acl, emb, dense, bm, fuse = s("acl"), s("embed"), s("dense"), s("bm25"), s("fuse")
        rr, ttft, gen = s("rerank"), s("ttft"), s("gen")
        if mode == "sequential":
            pre = acl + emb + dense + bm + fuse + rr
        elif mode == "parallel":
            pre = acl + max(emb + dense, bm) + fuse + rr
        else:                                                  # "timeout" and "cache30": reranker capped at 150 ms
            pre = acl + max(emb + dense, bm) + fuse + min(rr, 150)
        return pre + ttft + gen, pre + ttft, pre

    print(f"{'design':<44}{'total p50':>10}{'p95':>7}{'p99':>7}  {'first token p50/p95':>20}  {'retrieval p50/p95/p99':>24}  (ms)")
    for mode, label in (("sequential", "sequential stages"), ("parallel", "dense and BM25 in parallel"),
                        ("timeout", "+ reranker capped at 150 ms (fallback to fused order)"),
                        ("cache30", "+ 30% of requests answered from cache")):
        tot, ft, pre = zip(*[request(mode) for _ in range(20000)])
        print(f"{label:<44}{pct(tot, .5):>10.0f}{pct(tot, .95):>7.0f}{pct(tot, .99):>7.0f}  "
              f"{pct(ft, .5):>9.0f}/{pct(ft, .95):<9.0f}  {pct(pre, .5):>7.0f}/{pct(pre, .95):.0f}/{pct(pre, .99):.0f}")
    print("\nRead the columns, not just the total. The LLM (first token + generation) is most of the total, so retrieval changes barely move")
    print("it; look at the 'retrieval' column: running dense and BM25 in parallel lowers the median, capping the reranker with a")
    print("fallback mostly cuts the TAIL (p95/p99), and a cache lowers the median and the cost but not the tail of the misses.")
    print("Streaming the answer makes the first-token time the one the user perceives.")
    print("\nFan-out: querying N independent sources in parallel and waiting for all of them. If one source is slow 1% of the time,")
    print("P(at least one is slow) = 1 - 0.99^N:")
    print("  " + "   ".join(f"N={n}: {100 * (1 - 0.99 ** n):.1f}%" for n in (1, 3, 6, 10, 20)))
    print("Mitigations: per-source timeouts with partial results, hedged requests, a central index instead of live federation for")
    print("slow sources, circuit breakers, and showing which sources did not answer.")


# ---------------------------------------------------------------------------
# PART 5 — index versions and release gates (real BM25 on a 16-document corpus)
# ---------------------------------------------------------------------------
VDOCS = {
    "v01": "Deployment guide: the deployment pipeline builds containers and deploys them to production.",
    "v02": "Approval workflow: managers send an approval after reviewing the request.",
    "v03": "Invoices are emailed monthly; finance archives all invoices.",
    "v04": "Migration plan: the database migration starts on Friday.",
    "v05": "Police report procedure: report a lost badge or stolen laptop to the police.",
    "v06": "Policy handbook: the leave policy, travel policy, security policy and remote work policy.",
    "v07": "Accounting close process: month end accounting tasks for the finance team.",
    "v08": "Account lockout: unlock your account after five failed attempts; account recovery steps.",
    "v09": "Managed services: the managed database service is operated by the platform team.",
    "v10": "Manager guide: how a manager approves time off; manager responsibilities and manager training.",
    "v11": "Incident INC-4412 postmortem: replica lag caused the failover test to fail.",
    "v12": "Incident INC-4413 postmortem: certificate expired on the status page.",
    "v13": "Printer setup: connect the office printer, install the driver.",
    "v14": "Parking permits are issued by facilities on the first floor.",
    "v15": "Holiday calendar: public holidays and company shutdown dates.",
    "v16": "Lunch menu: the cafeteria menu changes weekly.",
}
VGOLD = [  # (query, gold doc, slice)
    ("deploy", "v01", "morphology"), ("approve", "v02", "morphology"), ("invoice", "v03", "morphology"),
    ("migrate", "v04", "morphology"), ("deploying containers", "v01", "morphology"), ("approving requests", "v02", "morphology"),
    ("police", "v05", "similar words"), ("accounting", "v07", "similar words"), ("managed", "v09", "similar words"),
    ("account", "v08", "similar words"), ("manager", "v10", "similar words"), ("policy", "v06", "similar words"),
    ("INC-4412", "v11", "identifier"), ("INC-4413", "v12", "identifier"), ("printer", "v13", "ordinary"),
    ("parking permit", "v14", "ordinary"), ("holiday", "v15", "ordinary"), ("lunch menu", "v16", "ordinary"),
]


def tok_v1(text):
    return tok_basic(text)


def tok_v2(text):                      # 'aggressive stemming': keep the first 5 characters of each word
    return [w[:5] for w in tok_basic(text)]


def part5():
    banner("PART 5 — A change that helps one slice and hurts another: per-slice release gate (real BM25, 16 docs, 18 queries)")
    print("v1 = exact words. v2 = candidate index that truncates every word to 5 characters (a crude stemmer).\n")
    res = {}
    for name, tk in (("v1", tok_v1), ("v2", tok_v2)):
        bm = BM25(VDOCS, tk)
        for q, gold, sl in VGOLD:
            r = bm.rank(q)
            res[(name, q)] = (r[:1] == [gold], gold in r[:3], sl)
    slices = ["morphology", "similar words", "identifier", "ordinary"]
    print(f"{'slice':<16}{'n':>3}{'v1 hit@1':>10}{'v2 hit@1':>10}{'change':>9}")
    gate_ok = True
    allq = [q for q, _, _ in VGOLD]
    for sl in slices:
        qs = [q for q, _, s_ in VGOLD if s_ == sl]
        a = sum(res[("v1", q)][0] for q in qs) / len(qs)
        b = sum(res[("v2", q)][0] for q in qs) / len(qs)
        flag = "  <-- regression" if b < a - 0.05 else ""
        gate_ok &= b >= a - 0.05
        print(f"{sl:<16}{len(qs):>3}{a:>10.2f}{b:>10.2f}{b - a:>+9.2f}{flag}")
    a = sum(res[("v1", q)][0] for q in allq) / len(allq)
    b = sum(res[("v2", q)][0] for q in allq) / len(allq)
    print(f"{'overall':<16}{len(allq):>3}{a:>10.2f}{b:>10.2f}{b - a:>+9.2f}")
    fixed = [q for q in allq if not res[("v1", q)][0] and res[("v2", q)][0]]
    broken = [q for q in allq if res[("v1", q)][0] and not res[("v2", q)][0]]
    print(f"\nfixed by v2: {fixed}\nbroken by v2: {broken}")
    print(f"Gate (no slice may drop by more than 0.05, overall must not drop): "
          f"{'PASS' if gate_ok and b >= a else 'FAIL — do not switch the alias to v2'}")
    print("\nThe overall average rises, which is how a regression gets shipped. The slice view shows what v2 breaks.")
    print("Migration pattern: build v2 next to v1 (blue/green), run the golden set and the permission tests on v2, shadow some live")
    print("traffic, flip an alias for a small share of users, keep v1 for rollback. Changing the embedding model needs a")
    print("full re-embed of every chunk and a second index (vectors from different models cannot be mixed).")
    n, dims, price = 5_000_000, 1024, 0.02
    toks = 300
    print(f"\nRe-embedding {n:,} chunks of ~{toks} tokens: {n * toks / 1e6:,.0f}M tokens; at an assumed ${price}/1M tokens (hosted) that is "
          f"${n * toks / 1e6 * price:,.0f}; the new index needs {n * dims * 4 / 1e9:.0f} GB (float32, {dims} dims) beside the old one during the cutover.")


# ---------------------------------------------------------------------------
# PART 6 — operating: content gaps from the query log
# ---------------------------------------------------------------------------
def part6():
    banner("PART 6 — Mining the query log for content gaps (synthetic log of 300 queries)")
    rng = random.Random(17)
    vocab = {w for t in TEXT.values() for w in tok_basic(t)}
    covered = [q for q, _ in QUERIES]
    gaps = (["parental leave policy"] * 24 + ["stock options vesting schedule"] * 16 + ["relocation package for new hires"] * 9 +
            ["travel insurance abroad"] * 6 + ["parking permit renewal"] * 4)
    log = [rng.choice(covered) for _ in range(241)] + gaps
    rng.shuffle(log)

    def coverage(q):
        t = tok_basic(q)
        return sum(w in vocab for w in t) / len(t) if t else 1.0

    low = [q for q in log if coverage(q) < 0.5]
    print(f"{len(log)} queries; {len(low)} have fewer than half of their content words anywhere in the corpus (evidence is missing).")
    oov = Counter(w for q in low for w in set(tok_basic(q)) if w not in vocab)
    print("\nMost frequent words that appear in failed queries but nowhere in the corpus (content gaps, in order of demand):")
    for w, c in oov.most_common(6):
        ex = next(q for q in low if w in tok_basic(q))
        print(f"  {w:<12}{c:>4} queries   e.g. {ex!r}")
    flagged_ok = sum(coverage(q) < 0.5 for q in covered)
    print(f"\nFalse alarms among the {len(covered)} well-covered query types: {flagged_ok}")
    print("Real services add: zero-result rate, abstention rate, thumbs-down, re-asked questions, and 'which source answered'.")
    print("Review the top gaps weekly, route them to content owners, and add confirmed cases to the golden set (Day 4).")
    print("Caveat: out-of-vocabulary is a crude detector; paraphrases of covered topics look 'covered' to it and need the")
    print("embedding-based and judge-based checks from Day 4.")


# ---------------------------------------------------------------------------
# PART 7 — capacity and cost model
# ---------------------------------------------------------------------------
def part7():
    banner("PART 7 — Capacity and cost model (placeholder prices; replace with yours)")
    p_in, p_out = 0.50, 1.50                 # dollars per 1M tokens, assumed
    in_tok, out_tok = 3 * 300 + 250, 180     # prompt = 3 chunks of 300 tokens + instructions, answer length
    print(f"Per uncached query: {in_tok} input + {out_tok} output tokens -> ${(in_tok * p_in + out_tok * p_out) / 1e6:.5f} "
          f"(assumed ${p_in}/${p_out} per 1M in/out tokens).\n")
    print("Little's law: concurrent requests = arrival rate x time in system.  Peak is usually ~5x the daily average.\n")
    print(f"{'queries/day':>12}{'cache hit':>11}{'LLM calls/day':>15}{'cost/day $':>12}{'cost/1k q $':>13}{'peak QPS':>10}{'concurrent LLM @2 s':>21}")
    for qpd in (10_000, 1_000_000):
        for hit in (0.0, 0.3, 0.5):
            calls = qpd * (1 - hit)
            cost = calls * (in_tok * p_in + out_tok * p_out) / 1e6
            peak = qpd / 86400 * 5
            conc = peak * (1 - hit) * 2.0
            print(f"{qpd:>12,}{hit:>11.0%}{calls:>15,.0f}{cost:>12,.2f}{cost / qpd * 1000:>13.2f}{peak:>10.1f}{conc:>21.1f}")
    print("\nA cache saves cost in proportion to its hit rate, but only for requests that may share an answer (Part 3).")
    print("Other levers: shorter prompts (smaller k, reranker), a smaller model for easy questions, batching offline work, and")
    print("rate limits per user and per tenant so one client cannot consume the capacity of the others.")


# ---------------------------------------------------------------------------
# PART 8 — real latency (Ollama)
# ---------------------------------------------------------------------------
def http_json(path, payload=None, timeout=300):
    data = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(OLLAMA_URL + path, data, {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


EMBED_HINTS = ("embed", "bge", "minilm", "e5", "gte", "arctic")


def rag_prompt(query, user="bob"):
    ctx = [TEXT[d] for d in search(user, query, "pre")] or ["(no documents)"]
    return ("Answer using only the context. Cite the sentence you used. If the answer is not in the context, say you do not know.\n\n"
            "CONTEXT:\n" + "\n".join(f"- {c}" for c in ctx) + f"\n\nQUESTION: {query}\nANSWER:")


def part8(model):
    banner(f"PART 8 — Real generation latency with '{model}' on this machine")
    qs = [q for q, _ in QUERIES][:8]
    rows = []
    for i, q in enumerate(qs):
        t0 = time.time()
        r = http_json("/api/generate", {"model": model, "prompt": rag_prompt(q), "stream": False,
                                        "options": {"temperature": 0, "num_predict": 120}})
        wall = time.time() - t0
        ns = 1e9
        rows.append({"wall": wall, "load": r.get("load_duration", 0) / ns, "pe": r.get("prompt_eval_duration", 0) / ns,
                     "ev": r.get("eval_duration", 0) / ns, "pt": r.get("prompt_eval_count", 0), "et": r.get("eval_count", 0)})
    print(f"{'#':>2}{'wall s':>8}{'load s':>8}{'prompt tok':>11}{'prompt s':>9}{'out tok':>9}{'gen s':>7}{'tok/s':>7}")
    for i, r in enumerate(rows):
        print(f"{i:>2}{r['wall']:>8.2f}{r['load']:>8.2f}{r['pt']:>11}{r['pe']:>9.2f}{r['et']:>9}{r['ev']:>7.2f}{r['et'] / r['ev'] if r['ev'] else 0:>7.1f}")
    warm = [r for r in rows[1:]]
    w = sorted(r["wall"] for r in warm)
    print(f"\nFirst call (includes model load {rows[0]['load']:.1f} s): {rows[0]['wall']:.2f} s.   Warm calls: p50 {pct(w, .5):.2f} s, "
          f"max {w[-1]:.2f} s over {len(w)} calls.")
    print("Compare with the budget in Part 4 (assumed ~2 s total, ~0.65 s to the first token). Which stage dominates on your machine?")
    print("Questions to answer from YOUR numbers: how much of the wall time is prompt processing (grows with k and chunk size)")
    print("and how much is generation (grows with answer length)? What does a cold start cost, and would keep-alive or a smaller")
    print("model fit your budget?")


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description="Enterprise search and production RAG lab")
    ap.add_argument("--no-llm", action="store_true", help="skip Part 8 (Ollama)")
    ap.add_argument("--gen-model", help="Ollama chat model for Part 8")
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
        models = http_json("/api/tags", timeout=5).get("models", [])
    except (urllib.error.URLError, TimeoutError, OSError):
        print("\n[!] Ollama not reachable — skipping Part 8.")
        return
    chat = sorted((m for m in models if m.get("size", 0) < 20e9 and not any(h in m["name"].lower() for h in EMBED_HINTS)),
                  key=lambda m: m.get("size", 0))
    model = args.gen_model or (chat[0]["name"] if chat else None)
    if not model:
        print("\n[!] No chat model installed — `ollama pull qwen2.5:7b`, then re-run Part 8.")
        return
    try:
        part8(model)
    except (urllib.error.URLError, TimeoutError, OSError) as e:
        print(f"\n[!] Part 8 failed: {e}")


if __name__ == "__main__":
    main()
