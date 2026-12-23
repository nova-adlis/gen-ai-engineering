#!/usr/bin/env python3
"""
Lab W1-D3: Embeddings and Vector Similarity
============================================

OBJECTIVE
---------
Understand embeddings by building up to them:

  Part 1  Similarity metrics (cosine, dot product, Euclidean) on tiny hand-made
          vectors — and why scale matters.
  Part 2  Keyword search with TF-IDF vectors (sparse, lexical) and see it FAIL
          when the query shares no words with the answer.
  Part 3  (needs Ollama + an embedding model) Real dense embeddings finding the
          answer by MEANING, side by side with TF-IDF.

WHAT YOU SHOULD LEARN
---------------------
* An embedding is a list of numbers (a vector) that represents meaning; similar
  meaning -> nearby vectors.
* Cosine similarity compares DIRECTION and ignores length; for normalized
  vectors, cosine == dot product.
* Lexical search matches words; semantic search matches meaning. Each has
  failure modes, which is why production RAG often combines them (Week 3).
* Always embed queries and documents with the SAME model.

ARCHITECTURE
------------
    text ──> vectorizer ──> vector ──> similarity(query, each doc) ──> ranked docs
             (TF-IDF  |  Ollama embedding model)

TECHNOLOGIES
------------
Python 3.9+ standard library only. Ollama optional (Part 3).

USAGE
-----
    python3 embeddings_lab.py --no-llm
    python3 embeddings_lab.py                          # auto-detect an embedding model
    python3 embeddings_lab.py --embed-model nomic-embed-text
"""

import argparse
import json
import math
import re
import urllib.error
import urllib.request
from collections import Counter

OLLAMA_URL = "http://localhost:11434"

# ---------------------------------------------------------------------------
# PART 1 — Similarity metrics
# ---------------------------------------------------------------------------


def dot(a, b):
    # print(zip(a, b))
    return sum(x * y for x, y in zip(a, b))


def norm(a):
    return math.sqrt(dot(a, a))


def cosine(a, b):
    """cos(theta) = (a . b) / (|a| |b|)  in [-1, 1]. Ignores vector length."""
    na, nb = norm(a), norm(b)
    return dot(a, b) / (na * nb) if na and nb else 0.0


def euclidean(a, b):
    """Straight-line distance. Smaller = more similar. Sensitive to length."""
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))


def part1():
    print("=" * 72)
    print("PART 1 — Similarity metrics on toy vectors")
    print("=" * 72)
    # Hand-made 4-D "embeddings". Dimensions: [animal, pet, vehicle, speed]
    # Real embeddings have hundreds/thousands of dimensions that no human
    # can label — but the geometry works the same way.
    vecs = {
        "cat": [0.9, 0.9, 0.0, 0.2],
        "dog": [0.9, 0.8, 0.0, 0.3],
        "car": [0.0, 0.0, 0.9, 0.7],
        "BIG cat x5": [4.5, 4.5, 0.0, 1.0],  # same direction as 'cat', 5x longer
    }
    q = vecs["cat"]
    print(f"{'vs. cat':<12} {'cosine':>8} {'dot':>8} {'euclid':>8}")
    for name, v in vecs.items():
        print(
            f"{name:<12} {cosine(q, v):>8.3f} {dot(q, v):>8.3f} {euclidean(q, v):>8.3f}"
        )
    print("\nRead it:")
    print(" - cat~dog is high (similar meaning); cat~car is low.")
    print(" - 'BIG cat x5' has the SAME direction: cosine stays ~1, but dot grows and")
    print(
        "   euclidean distance becomes large. Cosine ignores magnitude; the others don't."
    )
    print(" - If vectors are normalized to length 1, cosine == dot product (what")
    print("   many vector databases rely on for speed).")


# ---------------------------------------------------------------------------
# PART 2 — Lexical search: TF-IDF (sparse vectors)
# ---------------------------------------------------------------------------
DOCS = [
    "Returns: ship the item to us within 30 days and we will reimburse the purchase price.",
    "Troubleshooting: if the device does not power up, hold the power button for ten seconds.",
    "Shipping: standard delivery takes 3 to 5 business days within the country.",
    "Account security: enable two-factor authentication in your profile settings.",
    "Billing: invoices are emailed on the first day of each month as a PDF.",
    "Our store opens at 9am and closes at 6pm, Monday through Saturday.",
    "Reset your password using the forgot password link on the login page.",
    "Warranty: hardware defects are covered for twelve months from the purchase date.",
]

QUERIES = [
    "get my money back",  # no word overlap with the returns doc
    "my laptop will not turn on",  # no content-word overlap with the power doc
    "when are invoices emailed",  # shares exact words -> lexical works fine
]

STOP = {
    "the",
    "a",
    "to",
    "of",
    "is",
    "my",
    "i",
    "do",
    "how",
    "we",
    "and",
    "will",
    "not",
    "it",
    "us",
    "for",
    "in",
    "on",
    "at",
    "our",
    "your",
    "if",
    "you",
    "from",
    "does",
    "when",
    "each",
    "within",
    "can",
    "up",
}


def tokenize(text):
    return [w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in STOP]


def build_tfidf(docs):
    """
    TF-IDF weight = term_frequency * inverse_document_frequency.
    Words that are frequent in ONE document but rare across the corpus score high.
    The vector is SPARSE: one dimension per vocabulary word, mostly zeros,
    so we store it as a dict {word: weight}.
    """
    n = len(docs)
    df = Counter()
    for d in docs:
        df.update(set(tokenize(d)))

    idf = {w: math.log((n + 1) / (c + 1)) + 1 for w, c in df.items()}

    def vectorize(text):
        tf = Counter(tokenize(text))
        return {
            w: c * idf[w] for w, c in tf.items() if w in idf
        }  # unseen words ignored

    return vectorize


def sparse_cosine(a, b):
    num = sum(v * b.get(k, 0.0) for k, v in a.items())
    den = math.sqrt(sum(v * v for v in a.values())) * math.sqrt(
        sum(v * v for v in b.values())
    )
    return num / den if den else 0.0


def tfidf_search(query, vectorize, doc_vecs):
    qv = vectorize(query)
    scored = sorted(
        ((sparse_cosine(qv, dv), i) for i, dv in enumerate(doc_vecs)), reverse=True
    )
    return scored


def part2():
    print("\n" + "=" * 72)
    print("PART 2 — Lexical (TF-IDF) search")
    print("=" * 72)
    vectorize = build_tfidf(DOCS)
    doc_vecs = [vectorize(d) for d in DOCS]
    for q in QUERIES:
        score, idx = tfidf_search(q, vectorize, doc_vecs)[0]
        verdict = (
            DOCS[idx][:55] + "..." if score > 0 else "(no match: zero word overlap)"
        )
        print(f"Q: {q!r}\n   top score {score:.3f} -> {verdict}")
    print(
        "\nLexical search needs shared WORDS. 'money back' vs 'reimburse the purchase price'"
    )
    print("means the same thing but shares nothing. That gap is what embeddings close.")


# ---------------------------------------------------------------------------
# PART 3 — Dense embeddings via Ollama
# ---------------------------------------------------------------------------
EMBED_HINTS = ("embed", "bge", "minilm", "e5", "gte", "arctic")


def ollama_models():
    try:
        with urllib.request.urlopen(f"{OLLAMA_URL}/api/tags", timeout=5) as r:
            return [m["name"] for m in json.load(r).get("models", [])]
    except (urllib.error.URLError, TimeoutError, OSError):
        return None  # None = server unreachable; [] = reachable but no models


def embed(texts, model):
    """POST /api/embed -> one dense vector per input text (all same dimension)."""
    body = json.dumps({"model": model, "input": texts}).encode()
    req = urllib.request.Request(
        f"{OLLAMA_URL}/api/embed", body, {"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=300) as r:
        return json.load(r)["embeddings"]


def part3(model):
    print("\n" + "=" * 72)
    print(f"PART 3 — Dense embeddings with '{model}'")
    print("=" * 72)
    # Some retrieval models (e.g. nomic-embed-text) were trained with task
    # prefixes; omitting them quietly lowers quality. Others need none.
    qp, dp = ("search_query: ", "search_document: ") if "nomic" in model else ("", "")

    doc_vecs = embed([dp + d for d in DOCS], model)
    print(
        f"Embedding dimension: {len(doc_vecs[0])}   |first doc| = {norm(doc_vecs[0]):.3f}"
    )
    print(f"First 5 numbers of doc 0: {[round(x, 3) for x in doc_vecs[0][:5]]}\n")

    vectorize = build_tfidf(DOCS)
    lex_vecs = [vectorize(d) for d in DOCS]
    q_vecs = embed([qp + q for q in QUERIES], model)

    for q, qv in zip(QUERIES, q_vecs):
        ranked = sorted(
            ((cosine(qv, dv), i) for i, dv in enumerate(doc_vecs)), reverse=True
        )
        s_dense, i_dense = ranked[0]
        s_lex, i_lex = tfidf_search(q, vectorize, lex_vecs)[0]
        print(f"Q: {q!r}")
        print(f"   dense : {s_dense:.3f} -> {DOCS[i_dense][:55]}...")
        lex_txt = DOCS[i_lex][:55] + "..." if s_lex > 0 else "(no match)"
        print(f"   tfidf : {s_lex:.3f} -> {lex_txt}")
    print(
        "\nCosine scores from different models are NOT comparable with each other; only"
    )
    print("the ranking within one model is meaningful.")


def main():
    ap = argparse.ArgumentParser(description="Embeddings lab")
    ap.add_argument("--no-llm", action="store_true", help="skip Part 3 (Ollama)")
    ap.add_argument("--embed-model", help="Ollama embedding model name")
    args = ap.parse_args()

    part1()
    part2()
    if args.no_llm:
        return
    models = ollama_models()
    if models is None:
        print(
            "\n[!] Ollama not reachable (is `ollama serve` running?). Skipping Part 3."
        )
        return
    model = args.embed_model or next(
        (m for m in models if any(h in m.lower() for h in EMBED_HINTS)), None
    )
    if not model:
        print("\n[!] No embedding model installed. Get one, then re-run:")
        print("      ollama pull nomic-embed-text")
        return
    part3(model)


if __name__ == "__main__":
    # main()

    models = ollama_models()
    print(models)
    part3("nomic-embed-text:latest")
