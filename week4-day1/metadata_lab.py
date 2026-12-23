#!/usr/bin/env python3
"""
Lab W4-D1: Metadata management and filtering for RAG
====================================================

OBJECTIVE
---------
Metadata is what lets retrieval answer "for WHICH customer, version, region, date, audience?".
Build and measure the machinery around it:

  Part 1  Schema + enrichment   validate documents, derive fields from paths / text / lineage,
                                quarantine bad records
  Part 2  Filter semantics      the classic bugs: missing vs null, string dates, case, lists
  Part 3  Versioning            effective dates, supersede chains, "as of" queries
  Part 4  Metadata index        postings/bitsets vs. scanning 50,000 chunks; filter planning
  Part 5  Metadata-aware retrieval  profile filters, self-query, recency boost, metadata-in-text:
                                what each fixes, measured on conflicting policy documents
  Part 6  (Ollama, optional)    LLM self-query (text -> filters): accuracy vs. rules, invented filters

WHAT YOU SHOULD LEARN
---------------------
* Many "wrong answers" are right answers from the WRONG version, region or tenant. Text
  similarity cannot see that — metadata can.
* Metadata needs a SCHEMA (types, enums, required fields), validation at ingestion, and
  controlled vocabularies; otherwise filters silently match nothing or the wrong thing.
* Filters have semantics (null handling, ordering, case) that cause silent bugs.
* Versioned knowledge needs validity intervals (valid_from / valid_to) and "as of" queries.
* Filters are applied BEFORE ranking, supported by a metadata index, and planned by selectivity.
* Self-query (turning the question into filters) helps when it is right and harms when it
  invents constraints — always validate extracted filters and have a fallback.

HONESTY NOTE
------------
Parts 3 and 5 use a SYNTHETIC policy corpus (28 short documents, same sentence structure,
different numbers per region/version) and BM25 retrieval, so the effect of metadata is isolated.
Real corpora are messier, and dense retrieval behaves differently. Part 4 timings depend on
your machine; the ratios are what matter. Part 6 uses a real model.

USAGE
-----
    python3 metadata_lab.py --no-llm
    python3 metadata_lab.py                       # + Part 6 (smallest installed chat model)
    python3 metadata_lab.py --gen-model qwen2.5:7b
"""

import argparse
import hashlib
import json
import math
import random
import re
import time
import urllib.error
import urllib.request
from collections import Counter, defaultdict

OLLAMA_URL = "http://localhost:11434"
AS_OF = "2024-06-30"       # "today" for the lab, so results are reproducible


def banner(t):
    print("\n" + "=" * 78 + f"\n{t}\n" + "=" * 78)


# ---------------------------------------------------------------------------
# PART 1 — Schema, validation, enrichment
# ---------------------------------------------------------------------------
SCHEMA = {   # field: (type, required, allowed values / pattern)
    "doc_id":     ("str",  True,  None),
    "source_uri": ("str",  True,  None),
    "title":      ("str",  True,  None),
    "topic":      ("enum", True,  {"refund", "shipping", "warranty", "retention", "support"}),
    "region":     ("enum", True,  {"EU", "US", "global"}),
    "product":    ("enum", False, {"basic", "pro", "all"}),
    "language":   ("enum", True,  {"en", "de", "fr"}),
    "audience":   ("enum", True,  {"public", "internal"}),
    "valid_from": ("date", True,  r"^\d{4}-\d{2}-\d{2}$"),
    "valid_to":   ("date", False, r"^\d{4}-\d{2}-\d{2}$"),
    "version":    ("str",  False, r"^\d+(\.\d+)*$"),
    "owner":      ("str",  False, None),
}
SYNONYMS = {  # controlled vocabulary: many spellings -> ONE canonical value
    "region": {"eu": "EU", "europe": "EU", "european union": "EU", "us": "US", "usa": "US", "united states": "US",
               "global": "global", "worldwide": "global"},
    "audience": {"public": "public", "external": "public", "internal": "internal", "staff": "internal"},
    "language": {"en": "en", "english": "en", "de": "de", "german": "de", "fr": "fr", "french": "fr"},
}
DEFAULTS = {"audience": "internal", "product": "all", "language": "en"}   # default-deny for audience (W3-D5)


def normalize(meta):
    out = dict(meta)
    for field, table in SYNONYMS.items():
        if field in out and isinstance(out[field], str):
            out[field] = table.get(out[field].strip().lower(), out[field])
    return out


def enrich_from_path(path):
    """policies/eu/refund-2024.md -> region=EU, topic=refund, valid_from=2024-01-01. Cheap, deterministic enrichment."""
    m = re.match(r".*/(?P<region>[a-z]+)/(?P<topic>[a-z]+)-(?P<year>\d{4})\.md$", path)
    if not m:
        return {}
    return {"region": m["region"], "topic": m["topic"], "valid_from": f"{m['year']}-01-01"}


def enrich_from_text(text):
    out = {}
    m = re.search(r"Effective:\s*(\S+)", text)
    if m:
        out["valid_from"] = m.group(1)           # kept RAW: validation, not the parser, decides if it is acceptable
    m = re.search(r"Audience:\s*(\w+)", text)
    if m:
        out["audience"] = m.group(1)
    return out


def validate(meta):
    errors = []
    for field, (typ, required, rule) in SCHEMA.items():
        v = meta.get(field)
        if v in (None, ""):
            if required:
                errors.append(f"missing required '{field}'")
            continue
        if typ == "enum" and v not in rule:
            errors.append(f"'{field}'={v!r} not in {sorted(rule)}")
        elif typ in ("date", "str") and isinstance(rule, str) and not re.match(rule, str(v)):
            errors.append(f"'{field}'={v!r} does not match {rule}")
    return errors


def part1():
    banner("PART 1 — Metadata schema, enrichment and validation at ingestion")
    raw = [
        ("policies/eu/refund-2024.md", "Effective: 2024-01-01\nAudience: public\nCustomers may return items within 45 days.",
         {"title": "Refund policy", "language": "English", "owner": "legal"}),
        ("policies/us/refund-2024.md", "Effective: 2024-01-01\nCustomers may return items within 30 days.",
         {"title": "Refund policy", "audience": "Staff"}),
        ("policies/europe-shipping.md", "Effective: 2024-03-01\nAudience: public\nStandard delivery takes 5 business days.",
         {"title": "Shipping", "region": "Europe", "topic": "shipping"}),
        ("policies/us/warranty.md", "Effective: 23/01/2023\nAudience: public\nProducts are covered for 12 months.",
         {"title": "Warranty", "region": "US", "topic": "warranty"}),
        ("policies/eu/support-2024.md", "Effective: 2024-01-01\nAudience: public\nSupport responds within 24 hours.",
         {"title": "Support", "product": "gold"}),
        ("policies/handbook.md", "General notes with no labels at all.", {"title": "Handbook"}),
    ]
    good, quarantine = [], []
    for path, text, front in raw:
        meta = {"doc_id": path.rsplit("/", 1)[-1][:-3] if "/" in path else path, "source_uri": path}
        meta.update(enrich_from_path(path))      # 1) derived from path
        meta.update(enrich_from_text(text))      # 2) derived from text (overrides path)
        meta.update(front)                       # 3) explicit front-matter wins
        meta = normalize(meta)                   # 4) controlled vocabularies
        for k, v in DEFAULTS.items():            # 5) safe defaults (audience defaults to the MOST restrictive)
            meta.setdefault(k, v)
        errs = validate(meta)
        (quarantine if errs else good).append((path, meta, errs))
    print(f"{len(good)} accepted, {len(quarantine)} quarantined (never indexed until fixed)\n")
    for path, meta, _ in good:
        print(f"  OK   {path:<30} -> region={meta['region']} topic={meta['topic']} valid_from={meta['valid_from']} "
              f"audience={meta['audience']} language={meta['language']}")
    for path, _, errs in quarantine:
        print(f"  FAIL {path:<30} -> " + "; ".join(errs))
    print("\nWhat happened: region 'Europe', language 'English' and audience 'Staff' were normalized to EU / en / internal;")
    print("a missing audience defaulted to INTERNAL (default-deny); the path supplied region/topic/year where it could.")
    print("An unparseable date (23/01/2023), an unknown product ('gold') and a file with no labels at all were caught")
    print("BEFORE they could silently break filters. In production, route quarantined records to an owner with the reasons.")
    print("\nLineage fields to add automatically at ingestion (not shown above): content_hash, ingested_at, parser_version,")
    print("chunker_version, embedding_model — so you can answer 'which pipeline produced this chunk?' and re-index safely.")


# ---------------------------------------------------------------------------
# PART 2 — Filter semantics
# ---------------------------------------------------------------------------
def part2():
    banner("PART 2 — Filter semantics: five classic silent bugs")

    docs = [{"id": "a", "year": 2024, "region": "EU", "tags": ["billing", "eu"]},
            {"id": "b", "year": 2023, "region": "US", "tags": ["billing"]},
            {"id": "c", "year": None, "region": "EU", "tags": []},          # null
            {"id": "d", "region": "eu", "tags": ["legal"]}]                 # year MISSING, lowercase region
    print("2a) NULL / missing handling. Filter: year != 2024")
    py = [d["id"] for d in docs if d.get("year") != 2024]
    sql = [d["id"] for d in docs if d.get("year") is not None and d["year"] != 2024]
    print(f"    Python-style (None != 2024 is True):        {py}")
    print(f"    SQL-style (NULL comparisons are 'unknown'):  {sql}")
    print("    Same query, different results. Decide the policy, document it, and test with null/missing rows.\n")

    print("2b) Dates and versions as strings")
    dates = ["2024-9-1", "2024-10-1"]
    print(f"    '2024-9-1' < '2024-10-1' as strings? {dates[0] < dates[1]}   (it compares '9' with '1')")
    print(f"    ISO zero-padded: '2024-09-01' < '2024-10-01'? {'2024-09-01' < '2024-10-01'}")
    v = ["1.9", "1.10"]
    print(f"    '1.9' < '1.10' as strings? {v[0] < v[1]}   as tuples? {tuple(map(int, v[0].split('.'))) < tuple(map(int, v[1].split('.')))}")
    print("    Store dates as ISO 8601 (or real timestamps) and versions as parsed tuples/ints.\n")

    print("2c) Case and vocabulary. Filter: region == 'EU'")
    hit = [d["id"] for d in docs if d.get("region") == "EU"]
    hit_norm = [d["id"] for d in docs if str(d.get("region", "")).upper() == "EU"]
    print(f"    exact match: {hit}   after normalizing at ingestion: {hit_norm}  (doc 'd' stored 'eu' was invisible)\n")

    print("2d) List-valued fields: tags")
    q = {"billing", "eu"}
    any_ = [d["id"] for d in docs if q & set(d["tags"])]
    all_ = [d["id"] for d in docs if q <= set(d["tags"])]
    print(f"    tags contain ANY of {sorted(q)}: {any_}   ALL of them: {all_}   — say which one your API means.\n")

    print("2e) Filter on a value that does not exist")
    known = {d["region"].upper() for d in docs}
    want = "EMEA"
    print(f"    region == {want!r} returns nothing — is that 'no documents' or 'bad filter'? Known values: {sorted(known)}")
    print("    Validate filter values against the schema/known values; return an explicit error or a suggestion,")
    print("    not an empty result that the generator will turn into a confident 'I don't know'.")


# ---------------------------------------------------------------------------
# Synthetic policy corpus (Parts 3, 5)
# ---------------------------------------------------------------------------
TOPICS = {
    "refund":    ("Customers may return items within {n} days for a refund.",
                  {"EU": {2022: 14, 2023: 30, 2024: 45}, "US": {2022: 14, 2023: 30, 2024: 30}}),
    "shipping":  ("Standard delivery takes {n} business days.",
                  {"EU": {2022: 7, 2023: 6, 2024: 5}, "US": {2022: 6, 2023: 5, 2024: 4}}),
    "warranty":  ("Products are covered by a warranty of {n} months.",
                  {"EU": {2022: 24, 2023: 24, 2024: 36}, "US": {2022: 12, 2023: 12, 2024: 18}}),
    "retention": ("Account data is deleted {n} days after account closure.",
                  {"EU": {2022: 90, 2023: 60, 2024: 30}, "US": {2022: 180, 2023: 180, 2024: 90}}),
}
SUPPORT = ("Support responds to requests within {n} hours.",
           {"basic": {2023: 48, 2024: 24}, "pro": {2023: 8, 2024: 4}})


def build_corpus():
    docs = []
    for topic, (tpl, table) in TOPICS.items():
        for region, years in table.items():
            for year, n in years.items():
                docs.append({"id": f"{topic}-{region}-{year}", "text": tpl.format(n=n),
                             "meta": {"topic": topic, "region": region, "product": "all", "valid_from": f"{year}-01-01"}})
    tpl, table = SUPPORT
    for product, years in table.items():
        for year, n in years.items():
            docs.append({"id": f"support-{product}-{year}", "text": tpl.format(n=n),
                         "meta": {"topic": "support", "region": "global", "product": product, "valid_from": f"{year}-01-01"}})
    # SUPERSEDE CHAIN: valid_to of a version = valid_from of the next version of the same series
    series = defaultdict(list)
    for d in docs:
        m = d["meta"]
        series[(m["topic"], m["region"], m["product"])].append(d)
    for ds in series.values():
        ds.sort(key=lambda d: d["meta"]["valid_from"])
        for cur, nxt in zip(ds, ds[1:] + [None]):
            cur["meta"]["valid_to"] = nxt["meta"]["valid_from"] if nxt else "9999-12-31"
    random.Random(4).shuffle(docs)      # no accidental ordering advantage
    return docs


def valid_as_of(meta, as_of):
    return meta["valid_from"] <= as_of < meta["valid_to"]     # ISO dates compare correctly as strings


def part3(docs):
    banner("PART 3 — Versioning: validity intervals and 'as of' queries")
    series = sorted((d for d in docs if d["meta"]["topic"] == "refund" and d["meta"]["region"] == "EU"),
                    key=lambda d: d["meta"]["valid_from"])
    print("Refund policy, EU — a supersede chain (valid_to is derived from the next version's valid_from):")
    for d in series:
        m = d["meta"]
        print(f"   {d['id']:<18} valid {m['valid_from']} .. {m['valid_to']}   text: {d['text']}")
    for as_of in ("2022-06-30", "2023-06-30", AS_OF):
        hit = [d["id"] for d in series if valid_as_of(d["meta"], as_of)]
        print(f"   as of {as_of}: {hit}")
    n_current = sum(valid_as_of(d["meta"], AS_OF) for d in docs)
    print(f"\n{len(docs)} documents in total; {n_current} are valid today ({AS_OF}); exactly one per (topic, region, product) series.")
    print("\nDesign choices:")
    print("  is_current flag      cheap and simple; cannot answer 'what was the policy in 2022?'")
    print("  valid_from/valid_to  answers 'as of' queries; needs correct supersede chains and an audit trail")
    print("  version + product_version   needed when the USER's own product version decides which doc applies")
    print("  never overwrite in place    keep history (compliance), but exclude it from default retrieval")
    print("An 'as of' filter is just a range predicate: valid_from <= date < valid_to.")


# ---------------------------------------------------------------------------
# PART 4 — Metadata index
# ---------------------------------------------------------------------------
def popcount(x):
    return bin(x).count("1")


def part4(n=50_000, trials=60):
    banner(f"PART 4 — Metadata index: postings/bitsets vs. scanning {n:,} chunks")
    rng = random.Random(9)
    meta = [{"tenant": rng.randrange(200), "region": rng.choice(["EU", "US"]), "year": rng.choice([2020, 2021, 2022, 2023, 2024]),
             "audience": rng.choice(["public", "internal"]), "lang": rng.choice(["en", "en", "en", "de", "fr"])} for _ in range(n)]
    t0 = time.time()
    post = defaultdict(int)                       # (field, value) -> bitset of chunk positions
    for i, m in enumerate(meta):
        for f, v in m.items():
            post[(f, v)] |= 1 << i
    t_build = time.time() - t0
    print(f"built inverted bitsets for {len(post)} (field, value) pairs in {t_build:.2f}s  (done once at ingest; updated on change)")

    queries = [{"tenant": rng.randrange(200), "audience": "public", "year>=": 2023} for _ in range(trials)]

    def scan(q):
        return [i for i, m in enumerate(meta) if m["tenant"] == q["tenant"] and m["audience"] == q["audience"] and m["year"] >= q["year>="]]

    def indexed(q):
        years = 0
        for y in range(q["year>="], 2025):
            years |= post.get(("year", y), 0)
        parts = [post.get(("tenant", q["tenant"]), 0), post.get(("audience", q["audience"]), 0), years]
        parts.sort(key=popcount)                  # PLANNER: intersect the most selective condition first
        out = parts[0]
        for p in parts[1:]:
            if not out:
                break
            out &= p
        return out

    t0 = time.time()
    r1 = [len(scan(q)) for q in queries]
    t_scan = (time.time() - t0) / trials * 1000
    t0 = time.time()
    r2 = [popcount(indexed(q)) for q in queries]
    t_idx = (time.time() - t0) / trials * 1000
    print(f"filter: tenant = T AND audience = public AND year >= 2023   (avg {sum(r2) / trials:.0f} matching chunks of {n:,})")
    print(f"   linear scan of metadata : {t_scan:8.2f} ms/query")
    print(f"   bitset intersection     : {t_idx:8.2f} ms/query   ({t_scan / t_idx:.0f}x faster)   same results: {r1 == r2}")
    print("\nSelectivity (fraction of chunks that pass) drives the plan:")
    sel = {"audience=public": popcount(post[("audience", "public")]) / n,
           "region=EU": popcount(post[("region", "EU")]) / n,
           "tenant=17": popcount(post[("tenant", 17)]) / n,
           "tenant=17 AND year>=2023 AND public": sum(r2) / trials / n}
    for k, v in sel.items():
        plan = ("brute-force exact scoring over the matching rows" if v * n < 2000 else
                "ANN search with the filter applied INSIDE the traversal (pre-filter), oversampling if needed")
        print(f"   {k:<38} {v:>7.2%}  ({v * n:>7.0f} chunks)  -> {plan}")
    print("\nRule of thumb used by vector databases: a very selective filter (few thousand rows or fewer) -> score the")
    print("matches exactly; a loose filter -> filtered ANN. Range fields (dates) need an ordered structure (B-tree /")
    print("sorted array) rather than one posting list per distinct value. High-cardinality fields (tenant) are often")
    print("better handled with partitions/namespaces than with one giant filtered index.")


# ---------------------------------------------------------------------------
# BM25 (compact) for Parts 5-6
# ---------------------------------------------------------------------------
STOP = set("a an the of to in on for and or is are was be it its this that with by at as from do does did i my me you "
           "your we our can will what when how who which if after about get have has any not no than then so".split())


def stem(w):
    for suf in ("ing", "ed", "es", "ly", "s"):
        if len(w) > len(suf) + 3 and w.endswith(suf):
            return w[: -len(suf)]
    return w


def tokenize(t):
    return [stem(w) for w in re.findall(r"[a-z0-9]+", t.lower()) if w not in STOP]


class BM25:
    def __init__(self, texts, k1=1.5, b=0.75):   # texts: id -> text
        self.k1, self.b = k1, b
        self.toks = {i: tokenize(t) for i, t in texts.items()}
        self.tf = {i: Counter(t) for i, t in self.toks.items()}
        n = len(texts)
        self.avgdl = sum(len(t) for t in self.toks.values()) / n
        df = Counter(w for t in self.toks.values() for w in set(t))
        self.idf = {w: math.log(1 + (n - c + 0.5) / (c + 0.5)) for w, c in df.items()}

    def rank(self, query, allowed=None, boost=None):
        q = set(tokenize(query))
        out = []
        for i, tf in self.tf.items():
            if allowed is not None and i not in allowed:
                continue
            dl = len(self.toks[i])
            s = sum(self.idf[t] * tf[t] * (self.k1 + 1) / (tf[t] + self.k1 * (1 - self.b + self.b * dl / self.avgdl))
                    for t in q if t in tf)
            if boost:
                s *= boost(i)
            out.append((s, hashlib.md5(i.encode()).hexdigest(), i))     # deterministic pseudo-random tie-break
        out.sort(key=lambda x: (-x[0], x[1]))
        return [i for _, _, i in out]


# ---------------------------------------------------------------------------
# PART 5 — Metadata-aware retrieval
# ---------------------------------------------------------------------------
QUESTIONS = [  # (question, topic, user profile, as_of date for the gold answer, kind, region the ANSWER must come from)
    ("How many days do I have to return an item?", "refund", {"region": "EU"}, AS_OF, "current", "EU"),
    ("How many days do I have to return an item?", "refund", {"region": "US"}, AS_OF, "current", "US"),
    ("How long does standard delivery take?", "shipping", {"region": "EU"}, AS_OF, "current", "EU"),
    ("How long does standard delivery take?", "shipping", {"region": "US"}, AS_OF, "current", "US"),
    ("How long is the warranty on my product?", "warranty", {"region": "EU"}, AS_OF, "current", "EU"),
    ("How long is the warranty on my product?", "warranty", {"region": "US"}, AS_OF, "current", "US"),
    ("How long until my account data is deleted after closing?", "retention", {"region": "EU"}, AS_OF, "current", "EU"),
    ("How long until my account data is deleted after closing?", "retention", {"region": "US"}, AS_OF, "current", "US"),
    ("How fast does support respond?", "support", {"region": "EU", "product": "basic"}, AS_OF, "current", "global"),
    ("How fast does support respond?", "support", {"region": "US", "product": "pro"}, AS_OF, "current", "global"),
    # historical: the QUESTION names a region and year that differ from the user's profile
    ("What was the refund window for EU customers in 2022?", "refund", {"region": "US"}, "2022-12-31", "historical", "EU"),
    ("What was the data retention period for US customers in 2023?", "retention", {"region": "EU"}, "2023-12-31", "historical", "US"),
    ("What was the shipping time for EU customers in 2023?", "shipping", {"region": "US"}, "2023-12-31", "historical", "EU"),
    ("What was the warranty for US customers in 2022?", "warranty", {"region": "EU"}, "2022-12-31", "historical", "US"),
]


def gold_id(docs, topic, region, product, as_of):
    return next(d["id"] for d in docs if d["meta"]["topic"] == topic and d["meta"]["region"] == region
                and d["meta"]["product"] == (product if topic == "support" else "all") and valid_as_of(d["meta"], as_of))


def self_query(question):
    """Rule-based text -> filters. (Part 6 compares with an LLM.)"""
    f = {}
    if re.search(r"\b(EU|Europe|European)\b", question):
        f["region"] = "EU"
    elif re.search(r"\b(US|USA|United States|American)\b", question):
        f["region"] = "US"
    m = re.search(r"\b(basic|pro)\b", question, re.I)
    if m:
        f["product"] = m.group(1).lower()
    m = re.search(r"\bin (20\d\d)\b", question)
    if m:
        f["as_of"] = f"{m.group(1)}-12-31"
    return f


def make_filter(topic_meta, profile, as_of, extracted=None):
    """Combine the user's profile (trusted, from the session) with constraints extracted from the question text."""
    region = (extracted or {}).get("region") or profile.get("region")
    product = (extracted or {}).get("product") or profile.get("product")
    as_of = (extracted or {}).get("as_of") or as_of

    def ok(meta):
        return (meta["region"] in (region, "global") and meta["product"] in (product, "all") and valid_as_of(meta, as_of))
    return ok


def part5(docs):
    banner("PART 5 — Metadata-aware retrieval on conflicting documents (BM25, 14 questions)")
    plain = BM25({d["id"]: d["text"] for d in docs})
    prefixed = BM25({d["id"]: f"Region: {d['meta']['region']}. Product: {d['meta']['product']}. "
                              f"Effective: {d['meta']['valid_from'][:4]}. {d['text']}" for d in docs})
    meta = {d["id"]: d["meta"] for d in docs}
    latest_year = {(m["topic"], m["region"], m["product"]): max(x["meta"]["valid_from"] for x in docs
                   if (x["meta"]["topic"], x["meta"]["region"], x["meta"]["product"]) == (m["topic"], m["region"], m["product"]))
                   for m in meta.values()}

    def recency(i):   # newer valid_from => bigger multiplier, regardless of region
        return 1 + 0.5 * (int(meta[i]["valid_from"][:4]) - 2022)

    def run(strategy, q, topic, profile, as_of, region):
        gold = gold_id(docs, topic, region, profile.get("product"), as_of)
        extracted = self_query(q)
        if strategy == "S0 no metadata":
            r = plain.rank(q)
        elif strategy == "S1 profile filter + valid today":
            ok = make_filter(None, profile, AS_OF)
            r = plain.rank(q, {i for i, m in meta.items() if ok(m)})
        elif strategy == "S2 profile + self-query + as-of":
            ok = make_filter(None, profile, AS_OF, extracted)
            r = plain.rank(q, {i for i, m in meta.items() if ok(m)})
        elif strategy == "S3 recency boost only":
            r = plain.rank(q, boost=recency)
        elif strategy == "S4 metadata in text + profile words":
            words = " ".join(f"{k} {v}" for k, v in profile.items())
            r = prefixed.rank(q + " " + words)
        return gold, r[0] if r else None

    strategies = ["S0 no metadata", "S1 profile filter + valid today", "S2 profile + self-query + as-of",
                  "S3 recency boost only", "S4 metadata in text + profile words"]
    print(f"{'strategy':<38} {'current: correct':>17} {'historical: correct':>20} {'wrong region':>13} {'stale version':>14}")
    for s in strategies:
        cur = hist = wr = stale = 0
        n_cur = sum(row[4] == "current" for row in QUESTIONS)
        n_hist = len(QUESTIONS) - n_cur
        for q, topic, profile, as_of, kind, region in QUESTIONS:
            gold, got = run(s, q, topic, profile, as_of, region)
            ok = got == gold
            cur += ok and kind == "current"
            hist += ok and kind == "historical"
            if not ok and got:
                gm, om = meta[gold], meta[got]
                wr += gm["region"] != om["region"]
                stale += gm["region"] == om["region"] and gm["product"] == om["product"] and om["valid_from"] != gm["valid_from"]
        print(f"{s:<38} {cur:>13}/{n_cur:<3} {hist:>16}/{n_hist:<3} {wr:>13} {stale:>14}")
    print("\nS0   all six versions of a topic have the same words -> a pseudo-random tie-break picks one (about 1 in 6).")
    print("S1   the user's PROFILE (region, plan) plus 'valid today' solves every current question, but is WRONG for")
    print("     historical questions: the profile says US, the question says 'EU customers in 2022'.")
    print("S2   self-query lets text constraints (EU, 2022) override the profile: region and date errors drop to zero.")
    print("     The one remaining miss is NOT a metadata error: the filter left 4 correct-region/date documents and BM25")
    print("     then ranked 'refund' above 'shipping' for 'shipping time' because the document says 'delivery' (vocabulary")
    print("     mismatch, Week 3). Filters narrow the candidates; they do not replace relevance ranking.")
    print("S3   a recency boost prefers new versions but cannot tell regions apart (wrong-region errors remain).")
    print("S4   metadata words in the chunk text help BM25 match region/plan but cannot select a date, so versions tie.")
    print("\nSelf-query on a question that mentions no constraint returns {} -> the profile still applies. Examples:")
    for q in ("How many days do I have to return an item?", "What was the refund window for EU customers in 2022?",
              "Is shipping to the US faster than to the EU?"):
        print(f"   {q!r:<66} -> {self_query(q)}")
    print("   The last one is the trap: it mentions BOTH regions; rules pick the first match and silently drop the other.")
    print("\nFallback policy when a filter returns too few results: relax in a fixed, logged order (e.g. drop the date,")
    print("then the product), say so in the answer, and never relax access-control filters.")


# ---------------------------------------------------------------------------
# PART 6 — LLM self-query (optional)
# ---------------------------------------------------------------------------
SQ_QUESTIONS = [  # (question, truth)
    ("What was the refund window for customers in Europe back in 2022?", {"region": "EU", "product": None, "year": 2022}),
    ("How fast does support respond on the pro plan?", {"region": None, "product": "pro", "year": None}),
    ("How long does delivery take?", {"region": None, "product": None, "year": None}),
    ("Our American customers ask about the warranty length in 2023", {"region": "US", "product": None, "year": 2023}),
    ("Is the data retention period for EU users shorter than it used to be?", {"region": "EU", "product": None, "year": None}),
    ("What does the basic plan include for support in the US?", {"region": "US", "product": "basic", "year": None}),
    ("How many days do customers have to return something?", {"region": None, "product": None, "year": None}),
    ("What was the shipping time in twenty twenty-two for the United States?", {"region": "US", "product": None, "year": 2022}),
    ("Tell me about the refund policy for non-EU customers", {"region": None, "product": None, "year": None}),   # negation: no clean filter
    ("Which changes happened between 2022 and 2024 for EU warranty?", {"region": "EU", "product": None, "year": None}),  # a range, not one year
]
SQ_SCHEMA = {"type": "object", "additionalProperties": False, "required": ["region", "product", "year"],
             "properties": {"region": {"enum": ["EU", "US", None]}, "product": {"enum": ["basic", "pro", None]},
                            "year": {"type": ["integer", "null"]}}}


def http_json(path, payload=None, timeout=300):
    data = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(OLLAMA_URL + path, data, {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


EMBED_HINTS = ("embed", "bge", "minilm", "e5", "gte", "arctic")


def llm_self_query(model, q):
    prompt = ("Extract search filters from the question. Use null for anything NOT explicitly stated; never guess.\n"
              "region: EU or US. product: basic or pro. year: a single 4-digit year, or null if absent or a range.\n"
              'Reply with JSON only: {"region": ..., "product": ..., "year": ...}\n\n'
              f"Question: {q}")
    r = http_json("/api/generate", {"model": model, "prompt": prompt, "stream": False, "format": SQ_SCHEMA,
                                    "options": {"temperature": 0, "num_predict": 80}})
    try:
        out = json.loads(r.get("response", ""))
    except json.JSONDecodeError:
        return None
    return {k: out.get(k) for k in ("region", "product", "year")} if isinstance(out, dict) else None


def rules_to_truth_shape(q):
    f = self_query(q)
    return {"region": f.get("region"), "product": f.get("product"), "year": int(f["as_of"][:4]) if "as_of" in f else None}


def part6(model):
    banner(f"PART 6 — LLM self-query ('{model}') vs. rules: text -> filters")
    rows = []
    for q, truth in SQ_QUESTIONS:
        llm_out = llm_self_query(model, q)
        rows.append((q, truth, rules_to_truth_shape(q), llm_out))
    def acc(idx):
        return sum(1 for r in rows if r[idx] == r[1])
    def invented(idx):
        return sum(1 for r in rows if r[idx] and any(r[idx][k] is not None and r[1][k] is None for k in r[1]))
    print(f"{'question':<66} {'rules':>7} {'LLM':>7}")
    for q, truth, rl, lm in rows:
        print(f"{q[:64]:<66} {'ok' if rl == truth else 'WRONG':>7} {'ok' if lm == truth else 'WRONG':>7}")
        if lm != truth:
            print(f"      truth={truth}\n      LLM  ={lm}")
    n = len(rows)
    print(f"\nexact-match accuracy: rules {acc(2)}/{n}, LLM {acc(3)}/{n};  INVENTED filters (stated nowhere): rules {invented(2)}, LLM {invented(3)}")
    print("An invented filter is worse than a missing one: it silently removes the right documents. Always validate the")
    print("JSON against the schema/enums, apply only fields that pass, log the extraction, and keep a fallback.")


def main():
    ap = argparse.ArgumentParser(description="Metadata and filtering lab")
    ap.add_argument("--no-llm", action="store_true", help="skip Part 6 (Ollama)")
    ap.add_argument("--gen-model", help="Ollama chat model for Part 6")
    args = ap.parse_args()

    docs = build_corpus()
    part1()
    part2()
    part3(docs)
    part4()
    part5(docs)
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
    except (urllib.error.URLError, TimeoutError, OSError, KeyError, ValueError) as e:
        print(f"\n[!] Part 6 failed: {e}")


if __name__ == "__main__":
    main()
