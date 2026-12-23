#!/usr/bin/env python3
"""
Lab W4-D3: Knowledge graphs and GraphRAG
========================================

OBJECTIVE
---------
Similarity search finds passages that LOOK like the question. Some questions are about RELATIONSHIPS
("who manages the team that owns the service that caused incident X?") or about the WHOLE corpus
("what were the main root causes this year?"). Build a small knowledge graph from text and measure when it
helps, what it costs, and how fragile it is.

  Part 1  The problem        BM25 on relational questions: support documents found in the top 4
  Part 2  Extraction         text -> (subject, relation, object) triples; precision/recall; entity resolution
  Part 3  Graph retrieval    traversal vs. plan-free neighbourhood expansion; effect of extraction quality
  Part 4  Aggregation        transitive closure and counting: things top-k retrieval cannot do
  Part 5  Global questions   communities + summaries vs. top-k chunks vs. stuffing everything
  Part 6  Cost and decision  build cost, update cost, when a graph is NOT worth it
  Part 7  (Ollama, optional) LLM triple extraction vs. the rules: precision, recall, effect on answers

WHAT YOU SHOULD LEARN
---------------------
* A graph answers relationship, multi-hop and aggregation questions that chunk similarity cannot.
* The graph is only as good as the extraction: missed triples break paths (0.8 recall per edge = 0.41 for a
  4-edge path), and unresolved aliases split one entity into several nodes.
* Plan-free neighbourhood expansion explodes with distance; a TRAVERSAL PLAN (usually produced by an LLM from the
  question) is what makes it precise. The LLM that writes the plan can be wrong too.
* GraphRAG-style community summaries target GLOBAL questions; for local factual questions they add cost, not value.
* Graph construction is an LLM call per chunk plus maintenance; use it only when the question mix needs it.

HONESTY NOTE
------------
The corpus is SYNTHETIC (23 short documents about incidents, teams and services) and tiny. Extraction uses
HAND-WRITTEN PATTERNS written against this corpus (a stand-in for an LLM extractor); they miss passive voice on
purpose, which is a normal limitation of rule extractors. Traversal PLANS are hand-written (an upper bound for an
LLM planner). Community 'summaries' are templates, not LLM text. Question types were chosen to show the effects:
the numbers are not benchmarks. Part 7 uses a real model; I tested only its plumbing against a fake server.

USAGE
-----
    python3 graphrag_lab.py --no-llm
    python3 graphrag_lab.py                          # + Part 7 (smallest installed chat model)
    python3 graphrag_lab.py --gen-model qwen2.5:7b
"""

import argparse
import json
import math
import random
import re
import time
import urllib.error
import urllib.request
from collections import Counter, defaultdict, deque

OLLAMA_URL = "http://localhost:11434"

# ---------------------------------------------------------------------------
# Corpus
# ---------------------------------------------------------------------------
DOCS = {
    "team-platform": "The Platform team owns auth-service and search-api. Maria Silva manages the Platform team.",
    "team-payments": "The Payments team owns billing-api and checkout. Jonas Weber manages the Payments team. Jonas reports to Lena Novak.",
    "team-data": "The Data team owns ledger-db and notifications. Tom Becker manages the Data team.",
    "team-mobile": "The Mobile team owns mobile-gateway. Priya Rao manages the Mobile team.",
    "people": "Maria Silva reports to Lena Novak, the CTO. Lena Novak also chairs the incident review board.",
    "svc-auth": "auth-service handles logins and sessions. auth-service depends on CloudNine.",
    "svc-billing": "billing-api handles card charges. billing-api depends on PayFast and ledger-db.",
    "svc-checkout": "checkout is the web shop flow. checkout depends on billing-api and auth-service.",
    "svc-search": "search-api serves product search. search-api depends on CloudNine.",
    "svc-ledger": "ledger-db stores financial records. ledger-db depends on CloudNine.",
    "svc-notifications": "notifications sends emails and push messages. notifications depends on MailRelay.",
    "svc-mobile": "mobile-gateway serves the mobile app. mobile-gateway depends on auth-service and notifications.",
    "vendor-cloudnine": "CloudNine is the hosting provider used by several services. It had two regional outages in 2024.",
    "vendor-payfast": "PayFast is the payment gateway vendor. Its API was slow during peak hours in 2024.",
    "vendor-mailrelay": "MailRelay is the email delivery vendor.",
    "inc-101": "INC-101 (2024-02-11): login failures. The incident was caused by auth-service. It affected checkout and mobile-gateway. Aisha Khan resolved INC-101.",
    "inc-102": "INC-102 (2024-03-05): card payments failed. The incident was caused by PayFast. It affected billing-api and checkout. Jonas resolved INC-102.",
    "inc-103": "INC-103 (2024-04-18): regional outage. The incident was caused by CloudNine. It affected auth-service, search-api and ledger-db. Aisha resolved INC-103.",
    "inc-104": "INC-104 (2024-05-02): ledger reports were delayed. The incident was caused by ledger-db. It affected billing-api. Tom Becker resolved INC-104.",
    "inc-105": "INC-105 (2024-06-09): password emails never arrived. The incident was caused by MailRelay. It affected notifications. M. Silva resolved INC-105.",
    "inc-106": "INC-106 (2024-07-22): second regional outage. The incident was caused by CloudNine. It affected search-api and ledger-db. It was resolved by Aisha Khan.",
    "inc-107": "INC-107 (2024-08-14): slow checkout during a sale. The incident was caused by PayFast. It affected checkout. It was resolved by Jonas Weber.",
    "inc-108": "INC-108 (2024-09-03): app crashes on start. The incident was caused by mobile-gateway. Priya Rao resolved INC-108.",
}

# Hand-labelled GOLD triples (subject, relation, object, source document). Aliases are already resolved here.
GOLD = [
    ("Platform team", "owns", "auth-service", "team-platform"), ("Platform team", "owns", "search-api", "team-platform"),
    ("Maria Silva", "manages", "Platform team", "team-platform"),
    ("Payments team", "owns", "billing-api", "team-payments"), ("Payments team", "owns", "checkout", "team-payments"),
    ("Jonas Weber", "manages", "Payments team", "team-payments"), ("Jonas Weber", "reports_to", "Lena Novak", "team-payments"),
    ("Data team", "owns", "ledger-db", "team-data"), ("Data team", "owns", "notifications", "team-data"),
    ("Tom Becker", "manages", "Data team", "team-data"),
    ("Mobile team", "owns", "mobile-gateway", "team-mobile"), ("Priya Rao", "manages", "Mobile team", "team-mobile"),
    ("Maria Silva", "reports_to", "Lena Novak", "people"),
    ("auth-service", "depends_on", "CloudNine", "svc-auth"),
    ("billing-api", "depends_on", "PayFast", "svc-billing"), ("billing-api", "depends_on", "ledger-db", "svc-billing"),
    ("checkout", "depends_on", "billing-api", "svc-checkout"), ("checkout", "depends_on", "auth-service", "svc-checkout"),
    ("search-api", "depends_on", "CloudNine", "svc-search"), ("ledger-db", "depends_on", "CloudNine", "svc-ledger"),
    ("notifications", "depends_on", "MailRelay", "svc-notifications"),
    ("mobile-gateway", "depends_on", "auth-service", "svc-mobile"), ("mobile-gateway", "depends_on", "notifications", "svc-mobile"),
    ("INC-101", "caused_by", "auth-service", "inc-101"), ("INC-101", "affected", "checkout", "inc-101"),
    ("INC-101", "affected", "mobile-gateway", "inc-101"), ("INC-101", "resolved_by", "Aisha Khan", "inc-101"),
    ("INC-102", "caused_by", "PayFast", "inc-102"), ("INC-102", "affected", "billing-api", "inc-102"),
    ("INC-102", "affected", "checkout", "inc-102"), ("INC-102", "resolved_by", "Jonas Weber", "inc-102"),
    ("INC-103", "caused_by", "CloudNine", "inc-103"), ("INC-103", "affected", "auth-service", "inc-103"),
    ("INC-103", "affected", "search-api", "inc-103"), ("INC-103", "affected", "ledger-db", "inc-103"),
    ("INC-103", "resolved_by", "Aisha Khan", "inc-103"),
    ("INC-104", "caused_by", "ledger-db", "inc-104"), ("INC-104", "affected", "billing-api", "inc-104"),
    ("INC-104", "resolved_by", "Tom Becker", "inc-104"),
    ("INC-105", "caused_by", "MailRelay", "inc-105"), ("INC-105", "affected", "notifications", "inc-105"),
    ("INC-105", "resolved_by", "Maria Silva", "inc-105"),
    ("INC-106", "caused_by", "CloudNine", "inc-106"), ("INC-106", "affected", "search-api", "inc-106"),
    ("INC-106", "affected", "ledger-db", "inc-106"), ("INC-106", "resolved_by", "Aisha Khan", "inc-106"),
    ("INC-107", "caused_by", "PayFast", "inc-107"), ("INC-107", "affected", "checkout", "inc-107"),
    ("INC-107", "resolved_by", "Jonas Weber", "inc-107"),
    ("INC-108", "caused_by", "mobile-gateway", "inc-108"), ("INC-108", "resolved_by", "Priya Rao", "inc-108"),
]
RELATIONS = ["owns", "manages", "reports_to", "depends_on", "caused_by", "affected", "resolved_by"]
ALIASES = {"Jonas": "Jonas Weber", "Aisha": "Aisha Khan", "M. Silva": "Maria Silva", "Maria": "Maria Silva"}

# (id, question, start entity, traversal plan, gold answer set, type). Plan step = (relation, direction)
QUESTIONS = [
    ("L1", "Who resolved INC-103?", "INC-103", [("resolved_by", "out")], {"Aisha Khan"}, "lookup"),
    ("L2", "What caused INC-104?", "INC-104", [("caused_by", "out")], {"ledger-db"}, "lookup"),
    ("L3", "Who resolved INC-106?", "INC-106", [("resolved_by", "out")], {"Aisha Khan"}, "lookup"),
    ("L4", "Who resolved INC-107?", "INC-107", [("resolved_by", "out")], {"Jonas Weber"}, "lookup"),
    ("H1", "Who manages the team that owns the service that caused INC-101?", "INC-101",
     [("caused_by", "out"), ("owns", "in"), ("manages", "in")], {"Maria Silva"}, "multi-hop"),
    ("H2", "Who manages the team that owns the service that caused INC-104?", "INC-104",
     [("caused_by", "out"), ("owns", "in"), ("manages", "in")], {"Tom Becker"}, "multi-hop"),
    ("H3", "Who manages the team that owns the service that caused INC-108?", "INC-108",
     [("caused_by", "out"), ("owns", "in"), ("manages", "in")], {"Priya Rao"}, "multi-hop"),
    ("H4", "Which vendor does the service that caused INC-101 depend on?", "INC-101",
     [("caused_by", "out"), ("depends_on", "out")], {"CloudNine"}, "multi-hop"),
    ("H5", "Whom does the person who resolved INC-105 report to?", "INC-105",
     [("resolved_by", "out"), ("reports_to", "out")], {"Lena Novak"}, "multi-hop"),
    ("H6", "Whom does the person who resolved INC-102 report to?", "INC-102",
     [("resolved_by", "out"), ("reports_to", "out")], {"Lena Novak"}, "multi-hop"),
    ("T1", "Whom does the manager of the team that owns the service that caused INC-101 report to?", "INC-101",
     [("caused_by", "out"), ("owns", "in"), ("manages", "in"), ("reports_to", "out")], {"Lena Novak"}, "4-hop"),
]
QTYPES = ("lookup", "multi-hop", "4-hop")

STOP = set("a an the of to in on for and or is are was be it its this that with by at as from do does did who whom what "
           "which how when where can will if about not no than then so their them they there into out up".split())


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
    return [stem(w) for w in out if w not in STOP]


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


# ---------------------------------------------------------------------------
# Extraction (rule-based stand-in for an LLM extractor)
# ---------------------------------------------------------------------------
PERSON = r"(?:[A-Z]\. [A-Z][a-z]+|[A-Z][a-z]+(?: [A-Z][a-z]+)?)"
SPLIT = re.compile(r",\s*(?:and\s+)?|\s+and\s+")


def sentences(text):
    return [s.strip().rstrip(".") for s in re.split(r"(?<![A-Z])\.\s+", text) if s.strip()]


def clean_entity(e):
    e = e.strip()
    e = re.sub(r"^the\s+", "", e)
    return e


def extract_rules(doc_id, text):
    """Pattern extractor. Handles active voice only. Returns raw triples WITHOUT alias resolution."""
    triples = []
    inc = re.match(r"(INC-\d+)", text)
    inc_id = inc.group(1) if inc else None
    for s in sentences(text):
        m = re.match(r"^The (\w+) team owns (.+)$", s)
        if m:
            for svc in SPLIT.split(m.group(2)):
                triples.append((f"{m.group(1)} team", "owns", clean_entity(svc), doc_id))
            continue
        m = re.match(rf"^({PERSON}) manages the (\w+) team$", s)
        if m:
            triples.append((m.group(1), "manages", f"{m.group(2)} team", doc_id))
            continue
        m = re.match(rf"^({PERSON}) reports to ({PERSON} {PERSON}|[A-Z][a-z]+ [A-Z][a-z]+)", s)
        if m:
            triples.append((m.group(1), "reports_to", m.group(2), doc_id))
            continue
        m = re.match(r"^([\w-]+) depends on (.+)$", s)
        if m:
            for dep in SPLIT.split(m.group(2)):
                triples.append((m.group(1), "depends_on", clean_entity(dep), doc_id))
            continue
        m = re.search(r"[Cc]aused by ([\w-]+)$", s)
        if m and inc_id:
            triples.append((inc_id, "caused_by", m.group(1), doc_id))
            continue
        m = re.match(r"^It affected (.+)$", s)
        if m and inc_id:
            for svc in SPLIT.split(m.group(1)):
                triples.append((inc_id, "affected", clean_entity(svc), doc_id))
            continue
        m = re.match(rf"^({PERSON}) resolved (INC-\d+)$", s)
        if m:
            triples.append((m.group(2), "resolved_by", m.group(1), doc_id))
    return triples


def resolve(triples, aliases=ALIASES):
    out = []
    for s, r, o, d in triples:
        out.append((aliases.get(s, s), r, aliases.get(o, o), d))
    return out


def prf(pred, gold):
    P, G = {t[:3] for t in pred}, {t[:3] for t in gold}
    tp = len(P & G)
    p = tp / len(P) if P else 0.0
    r = tp / len(G) if G else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return p, r, f, P - G, G - P


# ---------------------------------------------------------------------------
# Graph
# ---------------------------------------------------------------------------
class Graph:
    def __init__(self, triples):
        self.edges = sorted(set(triples))
        self.out = defaultdict(lambda: defaultdict(list))
        self.inn = defaultdict(lambda: defaultdict(list))
        self.nodes = set()
        for s, r, o, d in self.edges:
            self.out[s][r].append((o, d))
            self.inn[o][r].append((s, d))
            self.nodes |= {s, o}

    def walk(self, start, plan):
        """Follow a traversal plan. Returns (end entities, docs of the edges used)."""
        frontier, docs = {start}, set()
        for rel, direction in plan:
            nxt = set()
            for n in frontier:
                for o, d in (self.out if direction == "out" else self.inn)[n].get(rel, []):
                    nxt.add(o)
                    docs.add(d)
            frontier = nxt
        return frontier, docs

    def closure(self, start, rel, direction="in"):
        """Transitive closure along one relation (e.g. everything that depends, directly or not, on `start`)."""
        seen, dq = set(), deque([start])
        while dq:
            n = dq.popleft()
            for o, _ in (self.inn if direction == "in" else self.out)[n].get(rel, []):
                if o not in seen:
                    seen.add(o)
                    dq.append(o)
        return seen

    def neighbours(self, n):
        out = [(o, d) for rel in self.out[n].values() for o, d in rel]
        inn = [(s, d) for rel in self.inn[n].values() for s, d in rel]
        return out + inn

    def undirected_adj(self):
        adj = defaultdict(set)
        for s, _, o, _ in self.edges:
            adj[s].add(o)
            adj[o].add(s)
        return adj


def entity_links(question, nodes):
    """Entity linking: node names (and aliases) that appear in the question."""
    q = question
    found = [n for n in nodes if re.search(rf"(?<![\w-]){re.escape(n)}(?![\w-])", q)]
    found += [ALIASES[a] for a in ALIASES if a in q]
    return sorted(set(found))


def support_docs(gold_graph, start, plan):
    return gold_graph.walk(start, plan)[1]


def part_support(retrieved, needed):
    return len(needed & set(retrieved)) / len(needed) if needed else 1.0


# ---------------------------------------------------------------------------
# PART 1
# ---------------------------------------------------------------------------
def part1(bm, gold_graph):
    banner("PART 1 — Why similarity struggles with relationships")
    print("Corpus: 23 short documents about teams, services, vendors and incidents. For each question the 'support")
    print("documents' are the documents that hold the facts along the answer path (from the hand-labelled gold graph).\n")
    print(f"{'id':<4}{'type':<11}{'question':<82}{'support docs':>14}{'found in top-4':>16}")
    agg = defaultdict(lambda: [0, 0, 0.0])
    for qid, q, start, plan, ans, typ in QUESTIONS:
        need = support_docs(gold_graph, start, plan)
        top = bm.rank(q)[:4]
        frac = part_support(top, need)
        a = agg[typ]
        a[0] += frac == 1.0
        a[1] += 1
        a[2] += frac
        print(f"{qid:<4}{typ:<11}{q[:80]:<82}{len(need):>14}{len(need & set(top)):>10}/{len(need)}")
    print("\nBM25 top-4: all support documents found (and mean fraction found), by type:")
    for t in QTYPES:
        s, n, f = agg[t]
        print(f"   {t:<10} {s}/{n} complete   mean support recall {f / n:.2f}")
    print("\nOn a 23-document corpus a top-4 context is 17% of everything, so BM25 gets lucky on many questions. The misses")
    print("are the questions where a needed document is linked only through an ENTITY the question never names: the")
    print("document with Maria Silva's reporting line says nothing about INC-105, 'resolved' or 'M. Silva'. Part 3e repeats")
    print("the experiment on a larger corpus, where luck runs out.")


# ---------------------------------------------------------------------------
# PART 2
# ---------------------------------------------------------------------------
def part2():
    banner("PART 2 — Building the graph: extract triples, resolve entities, measure the extraction")
    raw = []
    for d, t in DOCS.items():
        raw += extract_rules(d, t)
    res = resolve(raw)
    for name, tr in (("rules, aliases NOT resolved", raw), ("rules + entity resolution", res)):
        p, r, f, extra, missing = prf(tr, GOLD)
        nodes = {x for t in tr for x in (t[0], t[2])}
        print(f"{name:<30} triples {len(set(t[:3] for t in tr)):>3}/{len(GOLD)} gold   precision {p:.2f}  recall {r:.2f}  F1 {f:.2f}   nodes {len(nodes)}")
    p, r, f, extra, missing = prf(res, GOLD)
    print("\nPer relation (rules + resolution):")
    by = defaultdict(lambda: [0, 0, 0])
    G = {t[:3] for t in GOLD}
    P = {t[:3] for t in res}
    for t in G:
        by[t[1]][1] += 1
        by[t[1]][0] += t in P
    for t in P:
        by[t[1]][2] += 1
    print(f"   {'relation':<12}{'found':>6}{'gold':>6}{'recall':>8}{'precision':>11}")
    for rel in RELATIONS:
        tp, g, pn = by[rel]
        print(f"   {rel:<12}{tp:>6}{g:>6}{tp / g:>8.2f}{tp / pn if pn else 0:>11.2f}")
    print("\nMissing triples (what the extractor did not find):")
    for s, r_, o in sorted(missing):
        d = next(g[3] for g in GOLD if g[:3] == (s, r_, o))
        print(f"   {s} --{r_}--> {o}      [{d}]")
    print("\nWhy they are missing: 'It was resolved by X' is PASSIVE voice and the patterns only cover the active form.")
    print("A rule extractor covers the templates it was written for; an LLM extractor covers more, with its own errors.")
    print("\nEntity resolution — one real-world person, several surface forms:")
    names = Counter()
    for s, r_, o, d in raw:
        for x in (s, o):
            if x in ALIASES or x in ("Maria Silva", "Jonas Weber", "Aisha Khan"):
                names[x] += 1
    for k, v in sorted(names.items()):
        print(f"   {k!r:<16} {v} mentions" + (f"  -> {ALIASES[k]!r}" if k in ALIASES else ""))
    print("Without resolution 'M. Silva' and 'Maria Silva' are two nodes and the path to 'Lena Novak' breaks (Part 3).")
    print("Resolution methods: alias tables, normalization rules, embeddings + a threshold, an LLM judge; always keep the")
    print("source mention so a merge can be audited and undone. Wrong merges (two people called 'J. Smith') are worse")
    print("than missed merges because they create paths that do not exist.")
    return raw, res


# ---------------------------------------------------------------------------
# PART 3
# ---------------------------------------------------------------------------
def plan_free(bm, graph, question, k=4, depth=3):
    """Plan-free neighbourhood expansion: BFS from the question's entities; docs ranked by (distance, BM25)."""
    seeds = entity_links(question, graph.nodes)
    dist = {s: 0 for s in seeds}
    dq = deque(seeds)
    while dq:
        n = dq.popleft()
        if dist[n] >= depth:
            continue
        for o, _ in graph.neighbours(n):
            if o not in dist:
                dist[o] = dist[n] + 1
                dq.append(o)
    docdist = {}
    for s, _, o, d in graph.edges:
        if s in dist or o in dist:
            dd = min(dist.get(s, 99), dist.get(o, 99))
            docdist[d] = min(docdist.get(d, 99), dd)
    sc = bm.scores(question)
    ranked = sorted(docdist, key=lambda d: (docdist[d], -sc[d], d))
    return ranked[:k], len(docdist)


def part3(bm, gold_graph, res_triples, raw_triples):
    banner("PART 3 — Graph retrieval: plan-free expansion vs. planned traversal, and how extraction quality limits both")
    g_ext = Graph(res_triples)
    g_nores = Graph(raw_triples)
    graphs = (("gold graph", gold_graph), ("extracted + resolved", g_ext), ("extracted, no resolution", g_nores))

    print("3a) Context of 4 documents. 'complete' = every support document is inside it.\n")
    print(f"{'method':<58}" + "".join(f"{t:>12}" for t in QTYPES) + f"{'all':>9}")

    def line(name, fn):
        cells, tot = [], [0, 0]
        for t in QTYPES:
            qs = [q for q in QUESTIONS if q[5] == t]
            ok = sum(fn(q) for q in qs)
            cells.append(f"{ok}/{len(qs)}")
            tot[0] += ok
            tot[1] += len(qs)
        print(f"{name:<58}" + "".join(f"{c:>12}" for c in cells) + f"{tot[0]}/{tot[1]}".rjust(9))

    line("BM25 top-4", lambda q: part_support(bm.rank(q[1])[:4], support_docs(gold_graph, q[2], q[3])) == 1.0)
    for name, g in graphs:
        line(f"plan-free expansion, depth 3 ({name})",
             lambda q, g=g: part_support(plan_free(bm, g, q[1])[0], support_docs(gold_graph, q[2], q[3])) == 1.0)
    for name, g in graphs:
        line(f"planned traversal ({name})",
             lambda q, g=g: part_support(sorted(g.walk(q[2], q[3])[1]), support_docs(gold_graph, q[2], q[3])) == 1.0
             and bool(g.walk(q[2], q[3])[1]))

    print("\n3b) The ANSWER itself (traversal returns entities, not just passages):\n")
    print(f"{'graph':<28}" + "".join(f"{t:>12}" for t in QTYPES) + f"{'all':>9}")
    for name, g in graphs:
        cells, tot = [], [0, 0]
        for t in QTYPES:
            qs = [q for q in QUESTIONS if q[5] == t]
            ok = sum(g.walk(q[2], q[3])[0] == q[4] for q in qs)
            cells.append(f"{ok}/{len(qs)}")
            tot[0] += ok
            tot[1] += len(qs)
        print(f"{name:<28}" + "".join(f"{c:>12}" for c in cells) + f"{tot[0]}/{tot[1]}".rjust(9))
    print("\n  Failures with the extracted graph: L3 and L4 ('resolved by' passive voice was not extracted);")
    print("  without resolution H5 and H6 also fail: 'M. Silva'/'Jonas' are separate nodes with no 'reports to' edge.")

    print("\n3c) Why plan-free expansion is not enough: how many documents lie within 3 hops of the question's entities?")
    for qid in ("L1", "H1", "T1"):
        q = next(x for x in QUESTIONS if x[0] == qid)
        top, n = plan_free(bm, gold_graph, q[1])
        need = support_docs(gold_graph, q[2], q[3])
        print(f"   {qid}: {n:>2} of {len(DOCS)} documents are within 3 hops; top-4 {top}; needed {sorted(need)}")
    print("  The neighbourhood grows fast (the graph is densely connected), so 'closest first' cannot tell the relevant")
    print("  path from its neighbours. Real systems prune with a PLAN: which relations to follow, in which direction,")
    print("  produced from the question (LLM text-to-graph-query) and validated against the schema.")

    print("\n3d) Fragility: remove a random 20% of gold edges (10 seeds) — answer accuracy of planned traversal by path length")
    rng_results = defaultdict(list)
    for seed in range(10):
        rnd = random.Random(seed)
        keep = [t for t in GOLD if rnd.random() >= 0.2]
        g = Graph(keep)
        for qid, q, start, plan, ans, typ in QUESTIONS:
            rng_results[len(plan)].append(g.walk(start, plan)[0] == ans)
    print(f"   {'path length':<14}{'measured':>10}{'expected 0.8^n':>16}")
    for n in sorted(rng_results):
        r = rng_results[n]
        print(f"   {n:<14}{sum(r) / len(r):>10.2f}{0.8 ** n:>16.2f}")
    print("  Each hop multiplies the risk. Extraction recall matters MORE for graphs than for chunk retrieval.")
    part3e(gold_graph)
    return g_ext


FIRST = ["Ana", "Ben", "Cara", "Dev", "Eli", "Fay", "Gus", "Hana", "Ivo", "Jade", "Kai", "Lia", "Max", "Nia", "Omar", "Pia"]
LAST = ["Adler", "Bauer", "Costa", "Dunn", "Egan", "Frey", "Gray", "Holt", "Ito", "Jain", "Katz", "Lund", "Moss", "Nash", "Orr", "Park"]
TEAMS = ["Alpha", "Bravo", "Delta", "Echo", "Foxtrot", "Gamma", "Helix", "Iris", "Jade", "Kilo", "Lima", "Metro", "Nova", "Onyx"]


def distractors(n, seed=7):
    """n extra documents with the SAME templates (teams, services, incidents) about entities that are NOT in the questions."""
    rnd = random.Random(seed)
    out = {}
    i = 0
    while len(out) < n:
        i += 1
        a, b, c = (f"svc-{rnd.randrange(100, 999)}" for _ in range(3))
        who = f"{rnd.choice(FIRST)} {rnd.choice(LAST)}"
        kind = i % 3
        if kind == 0:
            out[f"x-team-{i}"] = f"The {rnd.choice(TEAMS)}{i} team owns {a} and {b}. {who} manages the {rnd.choice(TEAMS)}{i} team."
        elif kind == 1:
            out[f"x-svc-{i}"] = f"{a} handles background jobs. {a} depends on {b} and {c}."
        else:
            out[f"x-inc-{i}"] = (f"INC-{300 + i} (2024-0{1 + i % 9}-1{i % 9}): job failures. The incident was caused by {a}. "
                                 f"It affected {b} and {c}. {who} resolved INC-{300 + i}.")
    return out


def part3e(gold_graph):
    print("\n3e) Scale: add distractor documents written with the SAME templates (other teams, services, incidents).")
    print("    Average over 3 random distractor sets: how many of the 11 questions get ALL support documents into a")
    print("    4-document context?\n")
    print(f"    {'extra docs':>10}{'total docs':>12}{'BM25 top-4':>13}{'plan-free expansion':>22}{'planned traversal':>20}")
    for n in (0, 100, 300, 1000):
        tot = [0.0, 0.0, 0.0]
        seeds = (7, 8, 9)
        for seed in seeds:
            docs = dict(DOCS)
            docs.update(distractors(n, seed))
            bm = BM25(docs)
            tr = resolve([t for d, text in docs.items() for t in extract_rules(d, text)])
            g = Graph(tr)
            for qid, q, start, plan, ans, typ in QUESTIONS:
                need = support_docs(gold_graph, start, plan)
                tot[0] += part_support(bm.rank(q)[:4], need) == 1.0
                tot[1] += part_support(plan_free(bm, g, q)[0], need) == 1.0
                tot[2] += part_support(sorted(g.walk(start, plan)[1]), need) == 1.0 and bool(g.walk(start, plan)[1])
        k = len(seeds)
        print(f"    {n:>10}{len(DOCS) + n:>12}{tot[0] / k:>10.1f}/11{tot[1] / k:>19.1f}/11{tot[2] / k:>17.1f}/11")
    print("    (Small differences are noise: 8.0 -> 9.0 at 100 extra documents is not a gain. Read the trend up to 1,000.)")
    print("    BM25 slips as look-alike documents multiply (they share 'team', 'owns', 'manages', 'caused', 'resolved'):")
    print("    the rare incident id still finds the incident, but the team/manager documents lose to look-alikes.")
    print("    Entity-keyed traversal does not care how many unrelated documents exist. Its 9/11 is the extraction ceiling")
    print("    from Part 3 (passive voice), not a scale effect.")


# ---------------------------------------------------------------------------
# PART 4
# ---------------------------------------------------------------------------
def entities_in_docs(docs, nodes):
    text = " ".join(DOCS[d] for d in docs)
    return {n for n in nodes if re.search(rf"(?<![\w-]){re.escape(n)}(?![\w-])", text)}


def part4(bm, gold_graph, g_ext):
    banner("PART 4 — Aggregation: transitive closure and counting")
    services = {t[0] for t in GOLD if t[1] == "depends_on"} | {t[2] for t in GOLD if t[1] == "owns"}
    q = "Which services depend on CloudNine, directly or through other services?"
    gold_set = gold_graph.closure("CloudNine", "depends_on", "in") & services
    print(f"Q: {q}\n   gold ({len(gold_set)}): {sorted(gold_set)}\n")
    for k in (4, 8):
        top = bm.rank(q)[:k]
        found = entities_in_docs(top, services) & gold_set
        print(f"   BM25 top-{k}: documents {top}\n      services named inside them that are in the gold set: {len(found)}/{len(gold_set)}")
    cl = g_ext.closure("CloudNine", "depends_on", "in") & services
    print(f"   graph closure (extracted graph): {len(cl)}/{len(gold_set)} {sorted(cl)}")
    print("   Retrieval can only return passages; a model reading 4-8 passages would have to infer the transitive part")
    print("   from whichever happen to be retrieved. The graph computes it, and each answer carries its edge sources.\n")

    q2 = "How many incidents were caused by each root cause?"
    gold_counts = Counter(t[2] for t in GOLD if t[1] == "caused_by")
    ext_counts = Counter(t[2] for t in g_ext.edges if t[1] == "caused_by")
    print(f"Q: {q2}")
    print(f"   gold  : {dict(sorted(gold_counts.items(), key=lambda x: (-x[1], x[0])))}")
    print(f"   graph : {dict(sorted(ext_counts.items(), key=lambda x: (-x[1], x[0])))}   (identical: {ext_counts == gold_counts})")
    top = bm.rank(q2)[:4]
    n_inc = sum(1 for d in top if d.startswith("inc-"))
    print(f"   BM25 top-4 contains {n_inc} of the 8 incident documents: any count from it is at best a partial count.")
    print("\nCounting, ranking, filtering by date and 'all X such that Y' are database operations. A graph (or a plain")
    print("table!) answers them exactly; top-k retrieval cannot, however good the embedding model is.")


# ---------------------------------------------------------------------------
# PART 5
# ---------------------------------------------------------------------------
def louvain_local(adj_w, max_pass=20):
    """Greedy modularity optimisation (the first phase of the Louvain algorithm), deterministic.
    adj_w[u][v] = edge weight (number of relations between u and v)."""
    nodes = sorted(adj_w)
    m2 = sum(w for u in adj_w for w in adj_w[u].values())          # = 2m
    k = {u: sum(adj_w[u].values()) for u in nodes}
    comm = {u: u for u in nodes}
    tot = dict(k)                                                  # total degree of each community
    for _ in range(max_pass):
        moved = False
        for u in nodes:
            cu = comm[u]
            links = Counter()
            for v, w in adj_w[u].items():
                links[comm[v]] += w
            tot[cu] -= k[u]
            best_c, best_gain = cu, links.get(cu, 0) - tot[cu] * k[u] / m2
            for c in sorted(links):
                gain = links[c] - tot[c] * k[u] / m2
                if gain > best_gain + 1e-12:
                    best_c, best_gain = c, gain
            tot[best_c] += k[u]
            if best_c != cu:
                comm[u] = best_c
                moved = True
        if not moved:
            break
    groups = defaultdict(set)
    for u, c in comm.items():
        groups[c].add(u)
    return sorted(groups.values(), key=lambda g: (-len(g), sorted(g)[0]))


def weighted_adj(graph):
    adj = defaultdict(lambda: defaultdict(int))
    for s_, _, o, _ in graph.edges:
        adj[s_][o] += 1
        adj[o][s_] += 1
    return adj


def community_summary(members, graph):
    inc = sorted(m for m in members if m.startswith("INC-"))
    others = sorted(m for m in members if not m.startswith("INC-"))
    causes = Counter(o for s, r, o, _ in graph.edges if r == "caused_by" and s in members)
    cause_txt = ", ".join(f"{c} ({n})" for c, n in causes.most_common())
    return (f"Community of {len(members)} entities: {', '.join(others[:8])}. "
            f"Incidents: {', '.join(inc) if inc else 'none'}. Root causes: {cause_txt or 'none'}.")


def tokens(text):
    return int(len(text.split()) * 1.3)


def part5(bm, g_ext):
    banner("PART 5 — Global questions: community summaries vs. top-k chunks vs. everything")
    comms = louvain_local(weighted_adj(g_ext))
    print(f"Greedy modularity optimisation (Louvain phase 1) found {len(comms)} communities (sizes {[len(c) for c in comms]}).\n")
    summaries = [community_summary(c, g_ext) for c in comms]
    for i, s in enumerate(summaries, 1):
        print(f"  C{i}: {s}")
    q = "What were the main root causes of incidents this year, and how often did each occur?"
    all_inc = sorted(f"INC-{n}" for n in range(101, 109))
    need = set(all_inc)

    def covered(text):
        return {i for i in need if i in text}

    top4 = bm.rank(q)[:4]
    top4_txt = " ".join(DOCS[d] for d in top4)
    sum_txt = " ".join(summaries)
    all_txt = " ".join(DOCS.values())
    print(f"\nQ: {q}\n   facts needed: all {len(need)} incidents and their causes\n")
    print(f"   {'context':<40}{'tokens':>8}{'incidents covered':>20}")
    for name, txt in (("top-4 chunks", top4_txt), ("community summaries (map-reduce input)", sum_txt),
                      ("all 23 documents (stuffing)", all_txt)):
        print(f"   {name:<40}{tokens(txt):>8}{len(covered(txt)):>14}/{len(need)}")
    print("\n  A global question is 'query-focused summarization': the answer depends on EVERY document, so top-k cannot")
    print("  cover it however good the retriever is. GraphRAG pre-computes community summaries, then answers by")
    print("  map-reduce (summarize each community for the question, then combine). It pays at LARGE scale.")
    print("  At this scale, stuffing all documents is the better design: 23 documents fit easily in one prompt.")
    scale, per_chunk = 5000, 300
    print(f"\n  Scale check: a realistic chunk is ~{per_chunk} tokens (these toy documents are ~20). {scale:,} chunks = "
          f"{scale * per_chunk / 1e6:.1f}M tokens:")
    print("  far beyond any context window, so you need retrieval (local questions) or summaries (global questions).")
    print("\n  Caveats on the summaries above: they are TEMPLATES, not LLM text. Real community summaries are LLM calls, one per")
    print("  community (and per hierarchy level), can omit or distort facts, and go stale when the graph changes.")


# ---------------------------------------------------------------------------
# PART 6
# ---------------------------------------------------------------------------
def part6():
    banner("PART 6 — Cost and decision: when is a graph worth building?")
    chunks = len(DOCS)
    words = sum(len(t.split()) for t in DOCS.values())
    tin = int(words * 1.3)
    print(f"This lab: {chunks} chunks, {words} words (~{tin} tokens). Scaled estimates for an LLM extractor:\n")
    PRICE_IN, PRICE_OUT, TPS = 0.15, 0.60, 30.0     # illustrative placeholders: edit to your provider / model
    print(f"  assumptions (edit in the code): ${PRICE_IN}/1M input tokens, ${PRICE_OUT}/1M output tokens, {TPS:.0f} output tok/s local")
    print(f"  {'corpus':<22}{'chunks':>9}{'extract calls':>15}{'in tokens':>12}{'out tokens':>12}{'API $':>9}{'local hours':>13}")
    for label, n in (("this lab", chunks), ("10K chunks", 10_000), ("1M chunks", 1_000_000)):
        per_in = 450 + (tin / chunks if n == chunks else 300)   # instructions + chunk (300 tokens when scaled)
        per_out = 90                           # ~6 triples as JSON
        tin_t, tout_t = n * per_in, n * per_out
        cost = tin_t / 1e6 * PRICE_IN + tout_t / 1e6 * PRICE_OUT
        hours = n * per_out / TPS / 3600
        print(f"  {label:<22}{n:>9,}{n:>15,}{tin_t:>12,.0f}{tout_t:>12,.0f}{cost:>9,.2f}{hours:>13,.1f}")
    print("\n  Plus: entity resolution, community detection, community summaries (LLM calls per community and level),")
    print("  re-extraction when documents change, and evaluation. Embedding the same chunks is typically 1-2 orders of")
    print("  magnitude cheaper than LLM extraction, and has no 'wrong triple' failure mode.")

    print("\nUpdate cost: when ONE document changes you must (1) delete its old triples, (2) re-extract it, (3) re-resolve")
    print("its entities, (4) recompute affected communities and their summaries. Keep every triple's source document id")
    print("(as in this lab) so step 1 is possible.")

    print("\nDecision guide:")
    rows = [
        ("Questions are single-fact lookups in one passage", "vector/hybrid RAG; a graph adds cost only"),
        ("Questions chain relationships (owner of, manager of, depends on)", "knowledge graph + planned traversal"),
        ("Counting, filtering, transitive questions ('everything affected by X')", "graph or plain database tables"),
        ("Corpus-wide themes and summaries ('main risks this year')", "GraphRAG community summaries (or RAPTOR-style trees); stuffing if small"),
        ("Entities are already structured (CMDB, ontology, catalog)", "use that graph; no extraction needed"),
        ("Noisy text, no stable entity names", "expect low extraction quality; start with hybrid RAG and metadata"),
    ]
    for a, b in rows:
        print(f"  - {a:<72} -> {b}")


# ---------------------------------------------------------------------------
# PART 7 — real model (optional)
# ---------------------------------------------------------------------------
def http_json(path, payload=None, timeout=300):
    data = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(OLLAMA_URL + path, data, {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


EMBED_HINTS = ("embed", "bge", "minilm", "e5", "gte", "arctic")
TRIPLE_SCHEMA = {"type": "object", "required": ["triples"], "additionalProperties": False, "properties": {"triples": {
    "type": "array", "maxItems": 20, "items": {"type": "object", "required": ["subject", "relation", "object"],
                                                "additionalProperties": False,
                                                "properties": {"subject": {"type": "string"},
                                                               "relation": {"enum": RELATIONS},
                                                               "object": {"type": "string"}}}}}}


STATS = {"calls": 0, "secs": 0.0, "tokens": 0}


def llm_extract(model, doc_id, text):
    prompt = ("Extract facts from the text as triples. Allowed relations: "
              "owns (team owns service), manages (person manages team), reports_to (person reports to person), "
              "depends_on (service depends on service or vendor), caused_by (incident caused by service or vendor), "
              "affected (incident affected service), resolved_by (incident resolved by person). "
              "Use the exact names from the text; write teams as '<Name> team'; always put the incident id as the "
              "subject of caused_by, affected and resolved_by. Do not invent facts. "
              'Reply as JSON {"triples": [{"subject": ..., "relation": ..., "object": ...}]}.\n\n'
              f"Text: {text}")
    t0 = time.time()
    r = http_json("/api/generate", {"model": model, "prompt": prompt, "stream": False, "format": TRIPLE_SCHEMA,
                                    "options": {"temperature": 0, "num_predict": 400}})
    STATS["calls"] += 1
    STATS["secs"] += time.time() - t0
    STATS["tokens"] += int(r.get("eval_count", 0) or 0)
    try:
        items = json.loads(r.get("response", "")).get("triples", [])
    except (json.JSONDecodeError, AttributeError):
        return []
    out = []
    for t in items:
        if isinstance(t, dict) and all(isinstance(t.get(k), str) for k in ("subject", "relation", "object")):
            if t["relation"] in RELATIONS:
                out.append((t["subject"].strip(), t["relation"], t["object"].strip(), doc_id))
    return out


def part7(model):
    banner(f"PART 7 — LLM triple extraction with a real model ('{model}')")
    raw = []
    for d, t in DOCS.items():
        raw += llm_extract(model, d, t)
    res = resolve(raw)
    p, r, f, extra, missing = prf(res, GOLD)
    p0, r0, f0, _, _ = prf(resolve([x for d, t in DOCS.items() for x in extract_rules(d, t)]), GOLD)
    print(f"{'extractor':<26}{'triples':>9}{'precision':>11}{'recall':>8}{'F1':>7}")
    print(f"{'rules + resolution':<26}{'':>9}{p0:>11.2f}{r0:>8.2f}{f0:>7.2f}")
    print(f"{'LLM + alias resolution':<26}{len({t[:3] for t in res}):>9}{p:>11.2f}{r:>8.2f}{f:>7.2f}")
    print("\nExtra triples (not in gold) — hallucinated, mis-named or direction errors (first 8):")
    for s, r_, o in sorted(extra)[:8]:
        print(f"   {s} --{r_}--> {o}")
    print("Missing triples (first 8):")
    for s, r_, o in sorted(missing)[:8]:
        print(f"   {s} --{r_}--> {o}")
    g = Graph(res)
    ok = sum(g.walk(q[2], q[3])[0] == q[4] for q in QUESTIONS)
    print(f"\nPlanned-traversal answers from the LLM-built graph: {ok}/{len(QUESTIONS)} correct "
          f"(rules graph: see Part 3b; gold graph: {len(QUESTIONS)}/{len(QUESTIONS)})")
    print(f"Cost of building this tiny graph: {STATS['calls']} LLM calls, {STATS['secs']:.0f} s, {STATS['tokens']} output tokens "
          f"({STATS['secs'] / max(1, STATS['calls']):.1f} s per chunk). Multiply by your corpus size (Part 6).")
    print("Questions to answer from YOUR numbers: which relations did the model get wrong (direction? team naming?),")
    print("which of those would entity resolution or a stricter prompt fix, and how many calls/tokens did this take?")


def main():
    ap = argparse.ArgumentParser(description="Knowledge graph / GraphRAG lab")
    ap.add_argument("--no-llm", action="store_true", help="skip Part 7 (Ollama)")
    ap.add_argument("--gen-model", help="Ollama chat model for Part 7")
    args = ap.parse_args()

    bm = BM25(DOCS)
    gold_graph = Graph(GOLD)
    part1(bm, gold_graph)
    raw, res = part2()
    g_ext = part3(bm, gold_graph, res, raw)
    part4(bm, gold_graph, g_ext)
    part5(bm, g_ext)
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
    except (urllib.error.URLError, TimeoutError, OSError, KeyError, ValueError) as e:
        print(f"\n[!] Part 7 failed: {e}")


if __name__ == "__main__":
    main()
