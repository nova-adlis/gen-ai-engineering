#!/usr/bin/env python3
"""
Lab W3-D3: Embeddings, vector stores and semantic search — under the hood
=========================================================================

OBJECTIVE
---------
Build the pieces a vector database is made of, and measure their trade-offs:

  Part 1  Metrics      cosine vs. dot vs. L2 — when they agree, when they don't
  Part 2  ANN          brute force (exact) vs. IVF (clusters) vs. a navigable
                       small-world graph (the idea behind HNSW): recall vs. work
  Part 3  Quantization float32 vs. int8 vs. binary: memory vs. recall (+ rescoring)
  Part 4  Filtering    post-filter vs. pre-filter with a selective metadata filter
  Part 5  Mini store   a tiny vector store (SQLite): upsert / delete / filter / persist
  Part 6  (Ollama, optional) compare REAL embedding models: dimension, speed,
          retrieval quality, and why similarity thresholds don't transfer

WHAT YOU SHOULD LEARN
---------------------
* For unit-length vectors cosine, dot product and L2 give the SAME ranking.
  Normalization — not the metric name — is what matters.
* Exact search costs O(N) per query. ANN indexes (IVF, HNSW) trade a little
  recall for far less work, and expose a knob (nprobe / ef) to move along that curve.
* Quantization shrinks memory 4x-32x; rescoring with full vectors wins most of
  the recall back.
* A selective metadata filter applied AFTER the vector search can return fewer
  than k results (or none). Filter inside/before the search, or oversample.
* A "vector database" = vectors + ids + metadata + an index + CRUD + persistence.

HONESTY NOTE
------------
Parts 2-4 use SYNTHETIC clustered vectors (3,000 points, 16 dimensions) so the
pure-Python code runs in seconds. Real embeddings have 384-3,072 dimensions and
millions of points, and production indexes (HNSW in C/Rust) are far more
sophisticated. The trade-off curves have the same shape; the numbers do not
transfer. "Work" is counted in distance computations — a hardware-independent
proxy for latency. Part 6 uses real embedding models and real text.

TECHNOLOGIES
------------
Python 3.9+ standard library only (random, heapq, sqlite3, json). Ollama optional (Part 6).

USAGE
-----
    python3 vector_search_lab.py --no-llm
    python3 vector_search_lab.py                       # + Part 6: every installed embedding model
    python3 vector_search_lab.py --embed-models nomic-embed-text,all-minilm
"""

import argparse
import heapq
import json
import math
import random
import sqlite3
import time
import urllib.error
import urllib.request
from operator import mul

OLLAMA_URL = "http://localhost:11434"
WORK = [0]  # global counter of distance computations (our latency proxy)


def dot(a, b):
    WORK[0] += 1
    return sum(map(mul, a, b))


def norm(a):
    return math.sqrt(sum(x * x for x in a))


def unit(a):
    n = norm(a) or 1.0
    return [x / n for x in a]


def banner(t):
    print("\n" + "=" * 78 + f"\n{t}\n" + "=" * 78)


# ---------------------------------------------------------------------------
# SYNTHETIC DATA — clustered unit vectors (embeddings cluster by topic too)
# ---------------------------------------------------------------------------
def make_data(n=3000, dim=16, clusters=40, n_queries=100, seed=7):
    rng = random.Random(seed)
    centers = [[rng.gauss(0, 1) for _ in range(dim)] for _ in range(clusters)]
    pts = []
    for _ in range(n):
        c = rng.choice(centers)
        pts.append(unit([x + rng.gauss(0, 0.45) for x in c]))
    qs = []
    for _ in range(n_queries):
        p = rng.choice(pts)
        qs.append(unit([x + rng.gauss(0, 0.12) for x in p]))
    return pts, qs


def exact_topk(q, vecs, k, ids=None):
    ids = range(len(vecs)) if ids is None else ids
    return [i for _, i in heapq.nlargest(k, ((dot(q, vecs[i]), i) for i in ids))]


def recall(found, truth):
    return len(set(found) & set(truth)) / len(truth)


# ---------------------------------------------------------------------------
# PART 1 — Metrics
# ---------------------------------------------------------------------------
def part1(pts, qs):
    banner("PART 1 — Cosine vs. dot product vs. L2: normalization decides")
    a, b, c = [1.0, 0.0], [10.0, 1.0], [0.6, 0.8]   # b: long & almost parallel to a; c: short, 53° from a
    q = [1.0, 0.0]
    cos = lambda x, y: sum(map(mul, x, y)) / (norm(x) * norm(y))
    l2 = lambda x, y: math.dist(x, y)
    print("query q=[1,0]; docs a=[1,0] (unit)  b=[10,1] (long, nearly parallel)  c=[0.6,0.8] (unit, 53° away)")
    print(f"  {'doc':<4} {'cosine':>8} {'dot':>8} {'L2 dist':>9}")
    for name, v in (("a", a), ("b", b), ("c", c)):
        print(f"  {name:<4} {cos(q, v):>8.3f} {sum(map(mul, q, v)):>8.3f} {l2(q, v):>9.3f}")
    print("  ranking by cosine: a > b > c  |  by dot: b > a > c (the LONG vector wins)  |  by L2: a > c > b (b is 'far')")
    print("  Three metrics, three different orders — on un-normalized vectors.\n")

    agree = 0
    for qv in qs[:50]:
        by_dot = exact_topk(qv, pts, 10)
        by_l2 = [i for _, i in heapq.nsmallest(10, ((math.dist(qv, p), i) for i, p in enumerate(pts)))]
        agree += by_dot == by_l2
    print(f"On the UNIT-length synthetic data, top-10 by dot == top-10 by L2 for {agree}/50 queries.")
    print("Because for unit vectors:  |x-y|² = 2 - 2·cos(x,y)  and  dot = cos.")
    print("Rules: (1) use the metric the embedding model was trained with; (2) normalize at index AND query time")
    print("if you use dot/L2 so all three agree; (3) never mix models or normalization between queries and documents.")


# ---------------------------------------------------------------------------
# PART 2 — Approximate nearest neighbours
# ---------------------------------------------------------------------------
def kmeans(vecs, k, iters, rng):
    cents = [list(v) for v in rng.sample(vecs, k)]
    for _ in range(iters):
        groups = [[] for _ in range(k)]
        for i, v in enumerate(vecs):
            groups[max(range(k), key=lambda j: sum(map(mul, v, cents[j])))].append(i)
        for j, g in enumerate(groups):
            if g:
                cents[j] = unit([sum(vecs[i][d] for i in g) for d in range(len(vecs[0]))])
    groups = [[] for _ in range(k)]
    for i, v in enumerate(vecs):
        groups[max(range(k), key=lambda j: sum(map(mul, v, cents[j])))].append(i)
    return cents, groups


class IVF:
    """Inverted-file index: cluster the data; at query time scan only the `nprobe` nearest clusters."""

    def __init__(self, vecs, nlist=32, seed=1):
        self.vecs = vecs
        self.cents, self.lists = kmeans(vecs, nlist, 4, random.Random(seed))

    def search(self, q, k, nprobe):
        order = sorted(range(len(self.cents)), key=lambda j: -dot(q, self.cents[j]))[:nprobe]
        ids = [i for j in order for i in self.lists[j]]
        return exact_topk(q, self.vecs, k, ids)


class NSW:
    """
    Navigable small-world graph (single layer): each point links to ~M neighbours; search walks greedily
    toward the query, keeping the best `ef` candidates. HNSW adds a hierarchy of such graphs on top so the
    walk starts near the right region (that is what makes it scale ~logarithmically).
    """

    def __init__(self, vecs, M=16, ef_construction=100, m_max=32):
        self.vecs, self.M, self.m_max = vecs, M, m_max
        self.nbrs = []
        for i, v in enumerate(vecs):
            if i == 0:
                self.nbrs.append([])
                continue
            cand = self._search(v, ef_construction, limit=i)[:M]   # only nodes inserted so far
            self.nbrs.append([n for _, n in cand])
            for _, n in cand:
                self.nbrs[n].append(i)
                if len(self.nbrs[n]) > m_max:                      # prune: keep the closest links
                    self.nbrs[n] = [x for _, x in heapq.nlargest(
                        m_max, ((sum(map(mul, vecs[n], vecs[x])), x) for x in self.nbrs[n]))]

    def _search(self, q, ef, limit=None, entry=0):
        d0 = dot(q, self.vecs[entry])
        visited, cand, res = {entry}, [(-d0, entry)], [(d0, entry)]
        while cand:
            negs, c = heapq.heappop(cand)
            if len(res) >= ef and -negs < res[0][0]:
                break
            for n in self.nbrs[c]:
                if n in visited or (limit is not None and n >= limit):
                    continue
                visited.add(n)
                s = dot(q, self.vecs[n])
                if len(res) < ef or s > res[0][0]:
                    heapq.heappush(cand, (-s, n))
                    heapq.heappush(res, (s, n))
                    if len(res) > ef:
                        heapq.heappop(res)
        return sorted(res, reverse=True)

    def search(self, q, k, ef):
        return [i for _, i in self._search(q, max(ef, k))[:k]]


def part2(pts, qs, k=10):
    banner("PART 2 — Exact vs. approximate search: recall@10 against work per query")
    n = len(pts)
    truth = []
    WORK[0] = 0
    for q in qs:
        truth.append(exact_topk(q, pts, k))
    brute_work = WORK[0] / len(qs)
    print(f"{n:,} points, {len(pts[0])} dims, {len(qs)} queries.  Brute force: recall 100%, work = {brute_work:,.0f} distance computations/query\n")

    t = time.time()
    ivf = IVF(pts, nlist=32)
    t_ivf = time.time() - t
    t = time.time()
    nsw = NSW(pts)
    t_nsw = time.time() - t
    print(f"build time: IVF {t_ivf:.1f}s (k-means), graph {t_nsw:.1f}s   — ANN indexes cost time and memory to BUILD\n")

    print(f"{'index':<14} {'knob':<12} {'recall@10':>10} {'work/query':>11} {'vs brute force':>15}")
    for nprobe in (1, 2, 4, 8):
        WORK[0] = 0
        r = sum(recall(ivf.search(q, k, nprobe), t) for q, t in zip(qs, truth)) / len(qs)
        w = WORK[0] / len(qs)
        print(f"{'IVF (32 lists)':<14} {'nprobe=' + str(nprobe):<12} {r:>10.0%} {w:>11,.0f} {brute_work / w:>14.1f}x")
    for ef in (10, 20, 50, 100, 200):
        WORK[0] = 0
        r = sum(recall(nsw.search(q, k, ef), t) for q, t in zip(qs, truth)) / len(qs)
        w = WORK[0] / len(qs)
        print(f"{'graph (NSW)':<14} {'ef=' + str(ef):<12} {r:>10.0%} {w:>11,.0f} {brute_work / w:>14.1f}x")
    print("\nThe knob (nprobe / ef) moves you along a recall-vs-cost curve. At millions of points, brute force is")
    print("untenable and a few points of recall buy a 10-100x speed-up; at a few thousand points, brute force is fine.")
    print("HNSW (graph) is the common default; IVF(-PQ) is common when memory is tight; flat/exact for small data.")
    print("Here IVF beats the graph at low recall because this toy graph has ONE layer and 16 links per node; real")
    print("HNSW adds layers and is tuned with BUILD parameters (M, efConstruction) as well as the search parameter")
    print("(efSearch). Try M=8, efConstruction=40 in NSW(...): recall drops noticeably (ef=100: 96% -> 88%) — build settings matter as much.")


# ---------------------------------------------------------------------------
# PART 3 — Quantization
# ---------------------------------------------------------------------------
def popcount(x):
    return bin(x).count("1")


def quant_eval(pts, qs, k=10):
    truth = [exact_topk(q, pts, k) for q in qs]
    i8 = [[round(x * 127) for x in v] for v in pts]          # int8: map [-1, 1] to [-127, 127]

    def search_i8(q):
        qi = [round(x * 127) for x in q]
        return [i for _, i in heapq.nlargest(k, ((sum(map(mul, qi, v)), i) for i, v in enumerate(i8)))]

    def to_bits(v):                                           # binary: 1 bit per dimension (the sign)
        b = 0
        for x in v:
            b = (b << 1) | (x > 0)
        return b
    bits = [to_bits(v) for v in pts]

    def search_bin(q, rescore=0):                             # Hamming distance, optional float rescoring
        qb = to_bits(q)
        top = heapq.nsmallest(rescore or k, ((popcount(qb ^ b), i) for i, b in enumerate(bits)))
        ids = [i for _, i in top]
        return exact_topk(q, pts, k, ids) if rescore else ids

    avg = lambda f: sum(recall(f(q), t) for q, t in zip(qs, truth)) / len(qs)
    return avg(search_i8), avg(search_bin), avg(lambda q: search_bin(q, rescore=50))


def part3(pts, qs, k=10):
    banner("PART 3 — Quantization: memory vs. recall (and rescoring)")
    big_pts, big_qs = make_data(n=2000, dim=128, clusters=40, n_queries=50, seed=11)
    sets = (("dim=16", pts, qs), ("dim=128", big_pts, big_qs))
    res = {name: quant_eval(p, q) for name, p, q in sets}
    print(f"{'representation':<34} {'bytes/vec (16d)':>16} {'recall@10 (16d)':>16} {'bytes/vec (128d)':>17} {'recall@10 (128d)':>17}")
    rows = (("float32 (baseline)", 4, None), ("int8 scalar quantization", 1, 0),
            ("binary (1 bit/dim), Hamming", 1 / 8, 1), ("binary + rescore top-50 (float)", 1 / 8, 2))
    for name, b, idx in rows:
        r16 = "100%" if idx is None else f"{res['dim=16'][idx]:.0%}"
        r128 = "100%" if idx is None else f"{res['dim=128'][idx]:.0%}"
        print(f"{name:<34} {16 * b:>16g} {r16:>16} {128 * b:>17g} {r128:>17}")
    print("(float32 bytes/vector = 4 x dims: 64 B at 16d, 512 B at 128d.)")
    print("\nMemory at realistic scale — 10 million vectors x 768 dimensions:")
    n, d = 10_000_000, 768
    for name, b in (("float32", d * 4), ("float16", d * 2), ("int8", d), ("binary", d // 8)):
        print(f"   {name:<8} {n * b / 1e9:>7.1f} GB")
    print("   (+ index overhead: HNSW links are often 20-50% extra on top of the raw vectors, plus metadata and text.)")
    print("1 bit per dimension is brutal at 16 dims; with more dimensions there is redundancy to spare, and")
    print("rescoring the Hamming shortlist with full-precision vectors wins back most of the recall. These are")
    print("SYNTHETIC vectors — always measure on YOUR embeddings (and some models are trained to quantize well).")


# ---------------------------------------------------------------------------
# PART 4 — Metadata filtering
# ---------------------------------------------------------------------------
def part4(pts, qs, k=10, tenants=100):
    banner("PART 4 — Metadata filters: post-filter vs. pre-filter (1% selectivity)")
    rng = random.Random(3)
    tenant = [rng.randrange(tenants) for _ in pts]
    members = {t: [i for i, x in enumerate(tenant) if x == t] for t in range(tenants)}
    nsw = NSW(pts)
    rows = {"post-filter, top-k only": [0, 0.0], "post-filter, oversample 10x": [0, 0.0],
            "post-filter, oversample 100x": [0, 0.0], "pre-filter (filter, then search)": [0, 0.0],
            "graph ef=50, post-filter top-k": [0, 0.0]}
    for q in qs:
        t = rng.randrange(tenants)
        allowed = set(members[t])
        truth = exact_topk(q, pts, k, members[t])
        results = {
            "post-filter, top-k only": [i for i in exact_topk(q, pts, k) if i in allowed],
            "post-filter, oversample 10x": [i for i in exact_topk(q, pts, 10 * k) if i in allowed][:k],
            "post-filter, oversample 100x": [i for i in exact_topk(q, pts, 100 * k) if i in allowed][:k],
            "pre-filter (filter, then search)": exact_topk(q, pts, k, members[t]),
            "graph ef=50, post-filter top-k": [i for i in nsw.search(q, k, 50) if i in allowed],
        }
        for name, res in results.items():
            rows[name][0] += len(res)
            rows[name][1] += recall(res, truth)
    n = len(qs)
    print(f"Each query is restricted to one of {tenants} tenants (~{len(pts) // tenants} vectors each); asking for k={k}.\n")
    print(f"{'strategy':<34} {'avg results returned':>21} {'recall vs filtered truth':>25}")
    for name, (cnt, rec) in rows.items():
        print(f"{name:<34} {cnt / n:>21.1f} {rec / n:>25.0%}")
    print("\nA post-filter asks 'what are the 10 nearest in the WHOLE index?' and then throws most away — with a")
    print("selective filter it returns ~0 results although matching documents exist. Pre-filtering (or filtering")
    print("INSIDE the index traversal, as modern vector databases do) fixes recall; the cost is a slower or more")
    print("complex search (a very selective filter may switch the engine to brute force over the matching rows).")
    print("Access-control filters (Day 1) must be pre-filters: a post-filter that returns nothing 'for safety' is an")
    print("outage; one that returns other tenants' rows is a breach.")


# ---------------------------------------------------------------------------
# PART 5 — A mini vector store
# ---------------------------------------------------------------------------
class MiniStore:
    """
    What a vector database is, in ~40 lines: ids + vectors + metadata + text, CRUD, filtered search,
    persistence. Search here is exact (brute force) with the metadata filter applied BEFORE scoring.
    A production store adds an ANN index (HNSW/IVF), concurrency, replication, quantization and a query planner.
    """

    def __init__(self, path=":memory:"):
        self.db = sqlite3.connect(path)
        self.db.execute("CREATE TABLE IF NOT EXISTS items(id TEXT PRIMARY KEY, vec TEXT, meta TEXT, text TEXT)")

    def upsert(self, id, vec, meta=None, text=""):
        self.db.execute("INSERT OR REPLACE INTO items VALUES(?,?,?,?)",
                        (id, json.dumps(unit(vec)), json.dumps(meta or {}), text))
        self.db.commit()

    def delete(self, id):
        self.db.execute("DELETE FROM items WHERE id=?", (id,))
        self.db.commit()

    def count(self):
        return self.db.execute("SELECT COUNT(*) FROM items").fetchone()[0]

    def query(self, vec, k=3, where=None):
        q = unit(vec)
        scored = []
        for id, v, m, text in self.db.execute("SELECT id, vec, meta, text FROM items"):
            meta = json.loads(m)
            if where and any(meta.get(key) != val for key, val in where.items()):
                continue                                   # PRE-filter: never scored, never returned
            scored.append((dot(q, json.loads(v)), id, meta, text))
        return sorted(scored, reverse=True)[:k]


def part5():
    banner("PART 5 — A mini vector store: upsert / filter / delete / persist")
    import os
    import tempfile
    path = os.path.join(tempfile.mkdtemp(), "mini.db")
    s = MiniStore(path)
    rng = random.Random(5)
    base = {"pets": [1, 0, 0], "cars": [0, 1, 0], "food": [0, 0, 1]}
    docs = [("d1", "pets", "en", 2024, "cats and dogs"), ("d2", "pets", "de", 2021, "Katzen und Hunde"),
            ("d3", "cars", "en", 2024, "electric cars"), ("d4", "food", "en", 2023, "pasta recipes"),
            ("d5", "pets", "en", 2020, "old pet-care guide")]
    for id, topic, lang, year, text in docs:
        vec = [x + rng.gauss(0, 0.15) for x in base[topic]]
        s.upsert(id, vec, {"topic": topic, "lang": lang, "year": year}, text)
    q = [1, 0.1, 0]
    print(f"stored {s.count()} items. Query ≈ 'pets':")
    for sc, id, meta, text in s.query(q, 3):
        print(f"   {sc:.3f}  {id}  {meta}  {text}")
    print("with filter lang='en' (pre-filter):")
    for sc, id, meta, text in s.query(q, 3, where={"lang": "en"}):
        print(f"   {sc:.3f}  {id}  {meta}  {text}")
    s.upsert("d1", [0, 0, 1], {"topic": "food", "lang": "en", "year": 2025}, "UPDATED: now about food")
    print(f"after upsert('d1', ...) the id is REPLACED (still {s.count()} items); top hit for the pets query is now: "
          f"{s.query(q, 1)[0][1]}")
    s.delete("d2")
    print(f"after delete('d2'): {s.count()} items  (deletes must also remove vectors from any ANN index/caches)")
    s.db.close()
    s2 = MiniStore(path)
    print(f"reopened from disk: {s2.count()} items persisted at {path}")
    print("\nReal stores add: ANN indexes, hybrid (BM25 + vector) search, sharding/replication, RBAC, snapshots, and")
    print("hosted scaling. Options: pgvector (Postgres), Qdrant, Weaviate, Milvus, Chroma, FAISS (library), Elasticsearch/")
    print("OpenSearch/MongoDB/Redis vector features, and managed services (Pinecone and cloud-native offerings).")


# ---------------------------------------------------------------------------
# PART 6 — Real embedding models (Ollama)
# ---------------------------------------------------------------------------
KB = {
    "returns": "Customers may return unused items within 30 days of delivery for a full refund. Refunds are issued to the original payment method within 5 business days.",
    "shipping": "Standard shipping takes 3 to 7 business days. Express shipping takes 1 to 2 business days and costs 15 dollars. Orders over 75 dollars ship free.",
    "warranty": "All tents and backpacks carry a 2 year limited warranty against manufacturing defects. Normal wear and tear and misuse are not covered.",
    "intl": "We ship to Canada and the United Kingdom. International orders take 10 to 14 business days and customers pay import duties.",
    "loyalty": "Trail Club members earn 1 point per dollar spent. 100 points can be redeemed for a 5 dollar discount. Points expire after 12 months of account inactivity.",
    "support": "Customer support is available Monday to Friday from 8am to 6pm Pacific time by chat and phone. Email replies arrive within 24 hours.",
    "giftcard": "Gift cards never expire and cannot be redeemed for cash. Lost gift cards can be replaced only if the original receipt is provided.",
    "repairs": "Damaged zippers and torn seams can be repaired at our Portland workshop for a flat fee of 20 dollars. Repairs take about 2 weeks.",
    "pricematch": "We match the price of any authorized retailer within 14 days of purchase. Clearance and marketplace sellers are excluded.",
}
EVAL = [  # (question, gold doc id or None if unanswerable)
    ("How many days do I have to return an item for a refund?", "returns"),
    ("Does express shipping cost extra?", "shipping"),
    ("What does the warranty on tents cover?", "warranty"),
    ("Do you ship to the United Kingdom and how long does it take?", "intl"),
    ("How many points do I earn per dollar spent?", "loyalty"),
    ("When can I call customer support?", "support"),
    ("My backpack zipper broke, can you fix it and what will it cost?", "repairs"),
    ("Can I get my money back if I changed my mind after a couple of weeks?", "returns"),
    ("Do my reward points go away?", "loyalty"),
    ("Will you beat a competitor's lower price?", "pricematch"),
    ("What is the CEO's salary?", None),
    ("Do you sell kayaks?", None),
]
EMBED_HINTS = ("embed", "bge", "minilm", "e5", "gte", "arctic")


def http_json(path, payload=None, timeout=300):
    data = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(OLLAMA_URL + path, data, {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def embed(model, texts):
    return http_json("/api/embed", {"model": model, "input": texts})["embeddings"]


def run_model(model, use_prefix=True):
    qp, dp = ("search_query: ", "search_document: ") if (use_prefix and "nomic" in model) else ("", "")
    t0 = time.time()
    store = MiniStore()
    ids = list(KB)
    vecs = embed(model, [dp + KB[i] for i in ids])
    t_docs = (time.time() - t0) / len(ids) * 1000
    for i, v in zip(ids, vecs):
        store.upsert(i, v, {}, KB[i])
    hit1 = rr = 0.0
    top_ans, top_una = [], []
    t0 = time.time()
    for q, gold in EVAL:
        qv = embed(model, [qp + q])[0]
        res = store.query(qv, k=len(ids))
        if gold:
            order = [r[1] for r in res]
            rank = order.index(gold) + 1
            hit1 += rank == 1
            rr += 1 / rank
            top_ans.append(res[0][0])
        else:
            top_una.append(res[0][0])
    t_q = (time.time() - t0) / len(EVAL) * 1000
    n = sum(1 for _, g in EVAL if g)
    return {"dim": len(vecs[0]), "hit1": hit1 / n, "mrr": rr / n, "ms_doc": t_docs, "ms_q": t_q,
            "ans": sum(top_ans) / len(top_ans), "una": sum(top_una) / len(top_una), "raw_norm": norm(vecs[0])}


def part6(models):
    banner("PART 6 — Real embedding models on the same knowledge base (9 docs, 10 answerable + 2 unanswerable questions)")
    print(f"{'model':<26} {'dim':>5} {'hit@1':>6} {'MRR':>5} {'ms/doc':>7} {'ms/query':>9} {'top1 answerable':>16} {'top1 unanswerable':>18}")
    results = {}
    for m in models:
        try:
            r = run_model(m)
        except (urllib.error.URLError, TimeoutError, OSError, KeyError, ValueError) as e:
            print(f"{m:<26} failed: {e}")
            continue
        results[m] = r
        print(f"{m:<26} {r['dim']:>5} {r['hit1']:>6.0%} {r['mrr']:>5.2f} {r['ms_doc']:>7.0f} {r['ms_q']:>9.0f} "
              f"{r['ans']:>16.3f} {r['una']:>18.3f}")
    print("\nScore ranges differ between models, so a similarity threshold tuned on one model is meaningless on")
    print("another (Day 1, abstention). Re-tune it whenever you change the embedder. Note that the unanswerable")
    print("questions still get a 'nearest' document — vector search ALWAYS returns something.")
    for m in results:
        if "nomic" in m:
            r2 = run_model(m, use_prefix=False)
            print(f"\n{m} WITHOUT its task prefixes ('search_query: ' / 'search_document: '): "
                  f"hit@1 {r2['hit1']:.0%} (was {results[m]['hit1']:.0%}), MRR {r2['mrr']:.2f} (was {results[m]['mrr']:.2f})")
            print("Models trained with prefixes/instructions need them; others must NOT have them. Read the model card.")
    print("\nSelection checklist: retrieval quality on YOUR data (not just a leaderboard), dimension (memory/latency),")
    print("max input tokens, language/domain coverage, license/hosting, cost, and whether you can re-embed later.")
    print("Changing the model means re-embedding EVERYTHING; vectors from different models are not comparable.")


def main():
    ap = argparse.ArgumentParser(description="Vector search lab")
    ap.add_argument("--no-llm", action="store_true", help="skip Part 6 (Ollama)")
    ap.add_argument("--embed-models", help="comma-separated Ollama embedding models for Part 6")
    args = ap.parse_args()

    pts, qs = make_data()
    part1(pts, qs)
    part2(pts, qs)
    part3(pts, qs)
    part4(pts, qs)
    part5()

    if args.no_llm:
        return
    try:
        installed = [m["name"] for m in http_json("/api/tags", timeout=5).get("models", [])]
    except (urllib.error.URLError, TimeoutError, OSError):
        print("\n[!] Ollama not reachable — skipping Part 6.")
        return
    models = args.embed_models.split(",") if args.embed_models else \
        [m for m in installed if any(h in m.lower() for h in EMBED_HINTS)]
    if not models:
        print("\n[!] No embedding model installed — `ollama pull nomic-embed-text` (and e.g. `all-minilm`), then re-run.")
        return
    part6(models)


if __name__ == "__main__":
    main()
