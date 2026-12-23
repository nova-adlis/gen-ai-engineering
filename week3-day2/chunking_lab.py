#!/usr/bin/env python3
"""
Lab W3-D2: Document processing and chunking
===========================================

OBJECTIVE
---------
Take a messy web page through the INGESTION half of a RAG pipeline and measure
how each decision changes retrieval:

  Part 1  Parse      HTML -> clean text: boilerplate removal, table handling
  Part 2  Strategies fixed-size vs. sentence vs. recursive vs. structure-aware
                     (+ heading header) vs. semantic  — same questions, same retriever
  Part 3  Size sweep  how chunk size changes coverage, hit@1 and tokens sent
  Part 4  Overlap     what overlap buys and what it costs
  Part 5  Small-to-big  retrieve small pieces, hand the model the parent section
  Part 6  (Ollama, optional) dense retrieval over the same chunks

WHAT YOU SHOULD LEARN
---------------------
* Garbage in, garbage out: nav bars, cookie banners and flattened tables poison
  the index before any embedding model sees them.
* Chunking decides what CAN be retrieved. "Coverage" (does ANY chunk contain the
  whole answer?) is a hard ceiling that no retriever or reranker can beat.
* Chunks that lose their context ("Processing takes 10 business days" — of WHAT?)
  are unretrievable. Structure-aware chunks + a heading header fix this cheaply.
* Size is a trade-off: small = precise but fragmented; large = complete but
  diluted, costly and noisy. There is no universal best number — measure.

ARCHITECTURE
------------
  HTML ─► parse (drop nav/footer, keep headings, serialize tables) ─► sections
       ─► chunker(strategy, size, overlap) ─► chunks (+ metadata) ─► TF-IDF index
       ─► questions with gold answers ─► coverage / hit@k / MRR / tokens

HONESTY NOTE
------------
The page is a TOY (~3,200 characters of content) so you can read all of it, and
sizes are therefore small (150-2,400 characters). Real documents are 100x bigger
and sizes are in tokens (typically 200-1,000); the *trade-offs* are the same.
Retrieval is lexical TF-IDF, so absolute numbers will differ with dense
embeddings (Part 6) — compare strategies against each other, not to my numbers.

TECHNOLOGIES
------------
Python 3.9+ standard library only (html.parser, re, math). Ollama optional (Part 6).

USAGE
-----
    python3 chunking_lab.py --no-llm
    python3 chunking_lab.py                       # + Part 6 (auto-detect embedding model)
    python3 chunking_lab.py --embed-model nomic-embed-text
"""

import argparse
import json
import math
import re
import urllib.error
import urllib.request
from collections import Counter
from html.parser import HTMLParser

OLLAMA_URL = "http://localhost:11434"

# ---------------------------------------------------------------------------
# DATA — a messy help-center page: navigation, cookie banner, repeated sentence
# patterns under different headings, a table, and a footer.
# ---------------------------------------------------------------------------
HTML = """
<html><head><title>Help Center</title><style>.x{color:red}</style>
<script>trackPageView('help');</script></head><body>
<nav>Home | Shop | Support | Careers | Sign in</nav>
<div class="cookie">We use cookies to improve your experience. Accept all cookies.</div>
<h1>Northwind Outdoor Help Center</h1>

<h2>Returns</h2>
<p>Unused items can be returned within 30 days of delivery. Items must be in their original packaging with tags attached. Start a return from your order page and print the prepaid label; no label is needed for in-store returns.</p>
<p>Processing takes 5 business days after we receive the item. The refund goes back to the original payment method, and your bank may need a few extra days to post it. Final-sale items cannot be returned.</p>

<h2>Warranty claims</h2>
<p>Tents and backpacks carry a 2 year limited warranty against manufacturing defects. Normal wear and tear, fading, and damage from misuse are not covered. To start a claim, photograph the defect and submit the claim form on your account page.</p>
<p>Processing takes 10 business days after we receive the item. We will repair or replace the product at our discretion, and we ship it back at no cost to you.</p>

<h2>Repairs</h2>
<p>Zippers and seams can be repaired at the Portland workshop for a flat fee of 20 dollars. Repairs to waterproof coatings are quoted individually after inspection.</p>
<p>Processing takes 14 business days after we receive the item. Rush repairs are not available during the spring season.</p>

<h2>Shipping</h2>
<p>Orders over 75 dollars ship free with standard shipping within the United States. Orders placed before 2pm Pacific ship the same business day, and PO boxes are supported for standard shipping only.</p>
<table>
<tr><th>Region</th><th>Method</th><th>Days</th><th>Price (USD)</th></tr>
<tr><td>United States</td><td>Standard</td><td>3-7</td><td>6</td></tr>
<tr><td>United States</td><td>Express</td><td>1-2</td><td>15</td></tr>
<tr><td>Canada</td><td>Standard</td><td>10-14</td><td>12</td></tr>
<tr><td>Canada</td><td>Express</td><td>4-6</td><td>25</td></tr>
<tr><td>United Kingdom</td><td>Standard</td><td>10-14</td><td>18</td></tr>
<tr><td>United Kingdom</td><td>Express</td><td>5-7</td><td>30</td></tr>
</table>
<p>Customers pay import duties on international orders. Duties are collected by the carrier at delivery and are not refundable.</p>

<h2>Order tracking</h2>
<p>Tracking numbers are emailed when your order ships. Tracking updates can take up to 24 hours to appear after the label is created.</p>
<p>If a package shows as delivered but has not arrived, wait 48 hours and then contact support with your order number.</p>

<h2>Trail Club</h2>
<p>Members earn 1 point per dollar spent. 100 points can be redeemed for a 5 dollar discount at checkout, and points can be combined with any promotion.</p>
<p>Points expire after 12 months of account inactivity. Points cannot be transferred between accounts. Members also get early access to sales and a free annual gear check.</p>

<h2>Gift cards</h2>
<p>Gift cards never expire and cannot be redeemed for cash. They can be used online and in stores, and the balance can be checked on the gift card page.</p>
<p>Lost cards can be replaced only with the original receipt. Replacement takes 3 business days.</p>

<h2>Account and privacy</h2>
<p>You can request deletion of your account data from the privacy page. Deletion completes within 30 days. We keep order records for 7 years as required by tax law.</p>

<h2>Support</h2>
<p>Support is available Monday to Friday from 8am to 6pm Pacific time by chat and phone. Email replies arrive within 24 hours.</p>
<p>For urgent order problems, choose the chat option and mention your order number to be routed to the priority queue.</p>
<footer>&copy; 2024 Northwind Outdoor. All rights reserved. Privacy Policy | Terms of Use | Cookie settings</footer>
</body></html>
"""

# gold = lowercase strings that must ALL appear in a chunk for it to "contain the answer".
QUESTIONS = [
    # single-fact questions
    ("How long does warranty claim processing take?",             ["10 business days"]),
    ("How many days does return processing take?",                ["5 business days"]),
    ("How long do repairs take to process?",                      ["14 business days"]),
    ("How much is express shipping to Canada?",                   ["canada", "express", "4-6", "25"]),
    ("How long does standard shipping to the United Kingdom take?", ["united kingdom", "standard", "10-14"]),
    ("How many points do I need for a 5 dollar discount?",        ["100 points"]),
    ("When do my loyalty points expire?",                         ["12 months"]),
    ("What is the warranty period for backpacks?",                ["2 year"]),
    ("Can I replace a lost gift card?",                           ["original receipt"]),
    ("What is the fee to fix a broken zipper?",                   ["20 dollars"]),
    ("What are the support hours?",                               ["8am"]),
    ("Are import duties charged on orders to Canada?",            ["import duties"]),
    ("How long does account deletion take?",                      ["deletion completes within 30 days"]),
    ("How long can tracking updates take to appear?",             ["24 hours to appear"]),
    # multi-sentence questions: the full answer spans two sentences/paragraphs
    ("What must I do to start a warranty claim and how long will it take?", ["photograph the defect", "10 business days"]),
    ("What do I need to return an item and when will I get my refund?",     ["prepaid label", "5 business days"]),
]


# ---------------------------------------------------------------------------
# PART 1 — Parsing
# ---------------------------------------------------------------------------
SKIP_TAGS = {"nav", "footer", "script", "style", "head"}
BLOCK_TAGS = {"h1", "h2", "h3", "p", "li"}


class PageParser(HTMLParser):
    """
    Walk the HTML and emit STRUCTURED blocks: ("h1"|"h2"|"p", text) and ("table", rows).
    - tags in SKIP_TAGS (and elements whose class is 'cookie') are dropped: boilerplate
    - headings are kept as headings (structure is information!)
    - tables become a list of rows (list of cell strings), not a blob of text
    """

    def __init__(self):
        super().__init__()
        self.blocks, self._skip, self._buf = [], 0, None
        self._tag, self._table, self._row, self._cell = None, None, None, None

    def handle_starttag(self, tag, attrs):
        if tag in SKIP_TAGS or ("class", "cookie") in attrs:
            self._skip += 1
            self._skip_tag = tag
            return
        if self._skip:
            return
        if tag in BLOCK_TAGS:
            self._tag, self._buf = tag, []
        elif tag == "table":
            self._table = []
        elif tag == "tr" and self._table is not None:
            self._row = []
        elif tag in ("td", "th") and self._row is not None:
            self._cell = []

    def handle_endtag(self, tag):
        if self._skip:
            if tag in SKIP_TAGS or tag == "div":
                self._skip -= 1
            return
        if tag in BLOCK_TAGS and self._buf is not None:
            text = " ".join("".join(self._buf).split())
            if text:
                self.blocks.append((self._tag, text))
            self._buf = None
        elif tag in ("td", "th") and self._cell is not None:
            self._row.append(" ".join("".join(self._cell).split()))
            self._cell = None
        elif tag == "tr" and self._row is not None:
            self._table.append(self._row)
            self._row = None
        elif tag == "table" and self._table is not None:
            self.blocks.append(("table", self._table))
            self._table = None

    def handle_data(self, data):
        if self._skip:
            return
        if self._cell is not None:
            self._cell.append(data)
        elif self._buf is not None:
            self._buf.append(data)


def parse_blocks(html):
    p = PageParser()
    p.feed(html)
    return p.blocks


def naive_text(html):
    """The 'just strip the tags' approach many tutorials use."""
    text = re.sub(r"<(script|style).*?</\1>", " ", html, flags=re.S | re.I)
    text = re.sub(r"<[^>]+>", " ", text)
    text = text.replace("&copy;", "©")
    return " ".join(text.split())


def serialize_table(rows, mode):
    """flatten = one blob (headers separated from values);  rows = every row self-describing."""
    header, body = rows[0], rows[1:]
    if mode == "flatten":
        return " ".join(" ".join(r) for r in rows)
    return "\n".join("; ".join(f"{h}: {v}" for h, v in zip(header, r)) for r in body)


def build_sections(blocks, table_mode="rows"):
    """Group blocks under the nearest heading. Returns [{'path': 'Shipping', 'paras': [...]}, ...]."""
    sections, cur = [], None
    for kind, content in blocks:
        if kind in ("h1", "h2", "h3"):
            cur = {"path": content, "paras": []}
            sections.append(cur)
        elif cur is not None:
            cur["paras"].append(serialize_table(content, table_mode) if kind == "table" else content)
    return sections


def plain_text(sections):
    """What an unstructured chunker sees: headings and paragraphs as plain lines."""
    return "\n\n".join(s["path"] + "\n" + "\n\n".join(s["paras"]) for s in sections)


def est_tokens(text):
    return max(1, len(text) // 4)


def banner(title):
    print("\n" + "=" * 78 + f"\n{title}\n" + "=" * 78)


def part1():
    banner("PART 1 — Parsing: from HTML to clean, structured text")
    naive = naive_text(HTML)
    blocks = parse_blocks(HTML)
    clean = plain_text(build_sections(blocks, "rows"))
    flat = plain_text(build_sections(blocks, "flatten"))
    rows = plain_text(build_sections(blocks, "rows"))
    boiler = est_tokens(naive) - est_tokens(flat)
    print(f"NAIVE tag-stripping     : {est_tokens(naive):>4} tokens")
    print(f"   start: {naive[:150]}...")
    print(f"   end  : ...{naive[-125:]}")
    print(f"STRUCTURE-AWARE parse   : {est_tokens(flat):>4} tokens  (removed ≈{boiler} tokens of nav, cookie banner, footer, script/style)")
    bad = [w for w in ("cookie", "sign in", "all rights reserved", "trackpageview") if w in flat.lower()]
    print(f"   boilerplate still present after parsing: {bad or 'none'}")
    print(f"   kept {sum(k.startswith('h') for k, _ in blocks)} headings, "
          f"{sum(k == 'p' for k, _ in blocks)} paragraphs, {sum(k == 'table' for k, _ in blocks)} table")
    print(f"   + row-wise table serialization: {est_tokens(rows):>4} tokens "
          f"(+{est_tokens(rows) - est_tokens(flat)}: column names repeated on every row — the price of self-describing rows)")
    tbl = next(c for k, c in blocks if k == "table")
    print("\nThe shipping table, two ways:")
    print("   flattened : " + serialize_table(tbl, "flatten")[:130] + "...")
    print("      -> headers are far from their values; 'Canada Express 4-6 25' is guesswork for a model")
    print("   row-wise  :")
    for line in serialize_table(tbl, "rows").split("\n")[:2]:
        print("      " + line)
    print("      ... (each row is self-describing and can be retrieved on its own)")
    print("\nBoilerplate that survives into the index is retrieved too: a footer that says 'Cookie settings'")
    print("will outrank real content for a question about cookies — and it repeats on every page.")


# ---------------------------------------------------------------------------
# Retrieval + metrics (TF-IDF, same idea as Day 1)
# ---------------------------------------------------------------------------
STOP = set("a an the of to in on for and or is are was be it its this that with by at as from "
           "do does did i my me you your we our can will what when how who which if after about "
           "get have has any much many".split())


def toks(t):
    return [w for w in re.findall(r"[a-z0-9]+", t.lower()) if w not in STOP]


class Index:
    def __init__(self, texts):
        n = len(texts)
        df = Counter(w for t in texts for w in set(toks(t)))
        self.idf = {w: math.log((1 + n) / (1 + c)) + 1 for w, c in df.items()}
        self.vecs = [self._vec(t) for t in texts]

    def _vec(self, t):
        return {w: c * self.idf[w] for w, c in Counter(toks(t)).items() if w in self.idf}

    def rank(self, q):
        qv = self._vec(q)
        qn = math.sqrt(sum(v * v for v in qv.values())) or 1.0

        def cos(v):
            vn = math.sqrt(sum(x * x for x in v.values())) or 1.0
            return sum(x * v.get(w, 0.0) for w, x in qv.items()) / (qn * vn)
        return sorted(range(len(self.vecs)), key=lambda i: -cos(self.vecs[i]))


def contains(text, gold):
    t = text.lower()
    return all(g in t for g in gold)


def evaluate(chunks, ranker=None, k=3):
    """
    chunks: [{'text': body, 'index_text': what is embedded/indexed, 'sent': what the LLM is given}]
    coverage = some chunk contains the full answer  (ceiling for ANY retriever)
    hit@1 / hit@k / MRR = the best-ranked answer-bearing chunk, as in Day 1.
    tokens@k = average tokens placed in the prompt for the top-k chunks.
    """
    idx = ranker or Index([c["index_text"] for c in chunks])
    cov = h1 = hk = 0
    rr = tok = 0.0
    for q, gold in QUESTIONS:
        order = idx.rank(q)
        ranks = [r for r, i in enumerate(order, 1) if contains(chunks[i]["text"], gold)]
        if ranks:
            cov += 1
            rr += 1 / ranks[0]
            h1 += ranks[0] == 1
            hk += ranks[0] <= k
        tok += sum(est_tokens(chunks[i]["sent"]) for i in order[:k])
    n = len(QUESTIONS)
    return {"chunks": len(chunks), "avg_tok": sum(est_tokens(c["text"]) for c in chunks) / len(chunks),
            "coverage": cov / n, "hit1": h1 / n, "hitk": hk / n, "mrr": rr / n, "tok_k": tok / n}


# ---------------------------------------------------------------------------
# CHUNKERS — each returns [{'text', 'index_text', 'sent'}]
# ---------------------------------------------------------------------------
def mk(text, header=None):
    body = text.strip()
    return {"text": body, "index_text": (header + "\n" + body) if header else body,
            "sent": (header + "\n" + body) if header else body, "header": header}


def fixed_chars(text, size, overlap=0):
    """Cut every `size` characters, ignoring words, sentences and structure."""
    step = max(1, size - overlap)
    return [mk(text[i:i + size]) for i in range(0, len(text), step) if text[i:i + size].strip()]


def sentences(text):
    out = []
    for para in re.split(r"\n+", text):
        out += [s.strip() for s in re.split(r"(?<=[.!?])\s+", para) if s.strip()]
    return out


def pack(units, size, overlap_units=0, joiner=" "):
    """Greedily pack whole units (sentences) until `size` characters; optionally repeat the last units."""
    chunks, cur = [], []
    for u in units:
        if cur and len(joiner.join(cur + [u])) > size:
            chunks.append(joiner.join(cur))
            cur = cur[-overlap_units:] if overlap_units else []
        cur.append(u)
    if cur:
        chunks.append(joiner.join(cur))
    return [mk(c) for c in chunks]


def atoms(text, size, seps=("\n\n", "\n", ". ", " ")):
    """Recursively break text on the coarsest separator that gets every piece under `size`."""
    if len(text) <= size:
        return [text]
    if not seps:
        return [text[i:i + size] for i in range(0, len(text), size)]
    parts = text.split(seps[0])
    out = []
    for i, p in enumerate(parts):
        p = p + (seps[0] if i < len(parts) - 1 else "")
        out += atoms(p, size, seps[1:]) if len(p) > size else [p]
    return out


def recursive(text, size):
    """LangChain-style recursive splitter: split on paragraph, then line, then sentence, then word; merge up to size."""
    chunks, cur = [], ""
    for a in atoms(text, size):
        if len(cur) + len(a) <= size:
            cur += a
        else:
            if cur.strip():
                chunks.append(cur)
            cur = a
    if cur.strip():
        chunks.append(cur)
    return [mk(c) for c in chunks]


def structure_aware(sections, size, header=True):
    """One chunk per section (split inside a section only if it is too long); heading path kept as a header."""
    chunks = []
    for s in sections:
        body = "\n".join(s["paras"])
        hdr = s["path"] if header else None
        parts = [body] if len(body) <= size else [c["text"] for c in recursive(body, size)]
        chunks += [mk(p, hdr) for p in parts]
    return chunks


def semantic(text, min_chars=300, threshold=0.10):
    """Start a new chunk where adjacent sentences stop sharing vocabulary (a crude topic-shift detector)."""
    sents = sentences(text)
    idx = Index(sents)
    chunks, cur = [], [sents[0]]
    for i in range(1, len(sents)):
        a, b = idx.vecs[i - 1], idx.vecs[i]
        num = sum(v * b.get(w, 0.0) for w, v in a.items())
        den = (math.sqrt(sum(v * v for v in a.values())) * math.sqrt(sum(v * v for v in b.values()))) or 1.0
        if num / den < threshold and len(" ".join(cur)) >= min_chars:
            chunks.append(" ".join(cur))
            cur = []
        cur.append(sents[i])
    chunks.append(" ".join(cur))
    return [mk(c) for c in chunks]


def show_row(name, m):
    print(f"{name:<34} {m['chunks']:>6} {m['avg_tok']:>8.0f} {m['coverage']:>9.0%} {m['hit1']:>7.0%} "
          f"{m['hitk']:>7.0%} {m['mrr']:>6.2f} {m['tok_k']:>9.0f}")


HEAD = f"{'strategy':<34} {'chunks':>6} {'avg tok':>8} {'coverage':>9} {'hit@1':>7} {'hit@3':>7} {'MRR':>6} {'tok@3':>9}"


# ---------------------------------------------------------------------------
# PART 2 — Strategies at a comparable size
# ---------------------------------------------------------------------------
def part2(sections, text):
    banner("PART 2 — Chunking strategies compared (target ≈ 600 characters ≈ 150 tokens)")
    print(HEAD)
    print("-" * len(HEAD))
    flat_sections = build_sections(parse_blocks(HTML), "flatten")
    rows = [
        ("naive strip + fixed 600", fixed_chars(naive_text(HTML), 600)),
        ("clean + fixed 600, no overlap", fixed_chars(text, 600)),
        ("clean + fixed 600, 20% overlap", fixed_chars(text, 600, 120)),
        ("clean + sentence-pack 600", pack(sentences(text), 600)),
        ("clean + recursive 600", recursive(text, 600)),
        ("clean + semantic (topic shift)", semantic(text)),
        ("structure-aware (section chunks)", structure_aware(sections, 600, header=False)),
        ("structure-aware + heading header", structure_aware(sections, 600, header=True)),
        ("structure + header, FLATTENED table", structure_aware(flat_sections, 600, header=True)),
    ]
    for name, ch in rows:
        show_row(name, evaluate(ch))
    print("\ncoverage = share of questions where SOME chunk contains the whole answer (ceiling for any retriever).")
    print("tok@3    = average tokens put in the prompt when you send the top-3 chunks.")
    fx = fixed_chars(text, 600)
    low = text.lower()
    shown = False
    for q, gold in QUESTIONS:
        if any(contains(c["text"], gold) for c in fx):
            continue
        cut = next(g for g in gold if not any(g in c["text"].lower() for c in fx))
        pos = low.find(cut)
        edge = (pos // 600 + 1) * 600                     # fixed chunks end every 600 characters
        if pos < edge < pos + len(cut):
            print(f"\nBoundary cut (fixed 600, no overlap) — Q: {q!r}")
            print("   answer text: ..." + text[max(0, pos - 25):edge].replace("\n", "\\n") + "  ✂✂  "
                  + text[edge:pos + len(cut) + 15].replace("\n", "\\n") + "...")
            print(f"   '{cut}' straddles a chunk boundary, so no chunk contains it -> permanently unretrievable.")
            shown = True
            break
    if not shown:
        print("\n(no single-fact answer was cut at this alignment; try Part 3's smaller sizes)")
    print("\nHow to read this table (16 questions: ONE question = 6 points, and fixed-size cut points move whenever")
    print("the text shifts by a character — the 'naive strip' row beating 'clean fixed' is ALIGNMENT LUCK, not")
    print("proof that boilerplate helps):")
    print(" (1) coverage < 100% = the chunker destroyed an answer before retrieval began (two-sentence answers")
    print("     and cut-through-the-middle facts); (2) 'Processing takes N business days' repeats under three")
    print("     headings, and only chunks that carry their heading can be told apart; (3) structure-aware chunks")
    print("     reach 100% hit@1 with HALF the tokens of fixed-600 (tok@3 ~213 vs ~443); (4) a flattened table is")
    print("     still retrievable, but only the row-wise version is reliably readable by a generator.")


# ---------------------------------------------------------------------------
# PART 3 — Size sweep
# ---------------------------------------------------------------------------
def part3(sections, text):
    banner("PART 3 — Chunk size sweep (characters): fragments lose context, giants cost tokens")
    for label, make in (("fixed", lambda s: fixed_chars(text, s)),
                        ("recursive", lambda s: recursive(text, s)),
                        ("structure + header", lambda s: structure_aware(sections, s, True))):
        print(f"\n{label}")
        print(HEAD)
        for size in (150, 300, 600, 1200, 2400):
            show_row(f"  size {size}", evaluate(make(size)))
    print("\nHow to read this: (1) coverage and hit@1 drop at small sizes — answers get cut and fragments lose the")
    print("context that identifies them; (2) at 1200+ characters this toy page has only 2-3 chunks, so hit@1 is")
    print("trivially perfect — look at tok@3: it reaches ~797 tokens = the WHOLE page sent to the model; (3) in a")
    print("real corpus of thousands of chunks, oversized chunks also blur the embedding of any single fact, so")
    print("hit@k tends to fall as size grows — verify on YOUR corpus; (4) structure-aware chunks stay compact at")
    print("every large setting because section boundaries, not the size limit, decide the cuts.")


# ---------------------------------------------------------------------------
# PART 4 — Overlap
# ---------------------------------------------------------------------------
def part4(text):
    banner("PART 4 — Overlap: insurance against boundary cuts, paid for in index size")
    print(HEAD)
    print("-" * len(HEAD))
    for ov in (0, 30, 75, 150, 225):
        m = evaluate(fixed_chars(text, 300, ov))
        show_row(f"fixed 300, overlap {ov} ({100 * ov // 300}%)", m)
    base = len(fixed_chars(text, 300, 0))
    print(f"\nChunks grow {len(fixed_chars(text, 300, 150)) / base:.1f}x at 50% overlap (more embeddings to pay for, "
          f"more near-duplicates in the top-k).")
    print("The quality columns are NOT monotonic (one question = 6 points; cut positions shift with every overlap")
    print("setting) — a warning about reading small evals. What is robust: index size grows steeply with overlap,")
    print("coverage can recover when a cut answer is duplicated, and near-duplicate chunks crowd the top-k.")
    print("Splitting on sentences/sections removes most of the need; typical production overlaps are 0-20%.")


# ---------------------------------------------------------------------------
# PART 5 — Small-to-big (parent-child) retrieval
# ---------------------------------------------------------------------------
def part5(sections):
    banner("PART 5 — Small-to-big: match on small pieces, answer from the parent section")
    children, parents = [], []
    for s in sections:
        body = "\n".join(s["paras"])
        for piece in sentences(body):
            children.append(mk(piece, s["path"]))   # small, header-prefixed, precise to match
            parents.append(mk(body, s["path"]))     # what we actually hand to the LLM
    flat = evaluate(children)
    idx = Index([c["index_text"] for c in children])
    cov = h1 = 0
    tok = 0.0
    for q, gold in QUESTIONS:
        top = idx.rank(q)[0]
        h1 += contains(parents[top]["text"], gold)
        tok += est_tokens(parents[top]["sent"])
    n = len(QUESTIONS)
    print(HEAD)
    print("-" * len(HEAD))
    show_row("child sentences only (top-3 sent)", flat)
    print(f"{'small-to-big (top-1 child -> parent)':<34} {len(children):>6} {'':>8} {'':>9} "
          f"{h1 / n:>7.0%} {'':>7} {'':>6} {tok / n:>9.0f}")
    print("\nSmall pieces match precisely; the parent gives the generator enough surrounding text to answer fully")
    print("(and to disambiguate). The cost is the larger parent in the prompt. Variants: sentence-window,")
    print("parent-document retriever, hierarchical (summary -> section -> paragraph) indexes.")


# ---------------------------------------------------------------------------
# PART 6 — Dense retrieval (optional)
# ---------------------------------------------------------------------------
def http_json(path, payload=None, timeout=300):
    data = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(OLLAMA_URL + path, data, {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


EMBED_HINTS = ("embed", "bge", "minilm", "e5", "gte", "arctic")


class DenseRanker:
    def __init__(self, chunks, model):
        self.model = model
        self.qp, dp = ("search_query: ", "search_document: ") if "nomic" in model else ("", "")
        self.vecs = self._embed([dp + c["index_text"] for c in chunks])

    def _embed(self, texts):
        return http_json("/api/embed", {"model": self.model, "input": texts})["embeddings"]

    def rank(self, q):
        qv = self._embed([self.qp + q])[0]
        qn = math.sqrt(sum(x * x for x in qv)) or 1.0

        def cos(v):
            return sum(a * b for a, b in zip(qv, v)) / (qn * (math.sqrt(sum(b * b for b in v)) or 1.0))
        return sorted(range(len(self.vecs)), key=lambda i: -cos(self.vecs[i]))


def part6(sections, text, model):
    banner(f"PART 6 — Dense retrieval ('{model}') over the same chunks")
    print(HEAD)
    print("-" * len(HEAD))
    for name, ch in (("clean + fixed 600", fixed_chars(text, 600)),
                     ("clean + recursive 600", recursive(text, 600)),
                     ("structure-aware, no header", structure_aware(sections, 600, False)),
                     ("structure-aware + header", structure_aware(sections, 600, True))):
        show_row(name, evaluate(ch, DenseRanker(ch, model)))
    print("\nCompare with Part 2 (TF-IDF). Does the heading header help dense retrieval as much as lexical?")
    print("Do overly large chunks hurt more or less? (Embedding models also have a MAX INPUT LENGTH; text beyond")
    print("it is silently truncated — check your model's limit before choosing a chunk size.)")


def main():
    ap = argparse.ArgumentParser(description="Chunking lab")
    ap.add_argument("--no-llm", action="store_true", help="skip Part 6 (Ollama)")
    ap.add_argument("--embed-model", help="Ollama embedding model for Part 6")
    args = ap.parse_args()

    sections = build_sections(parse_blocks(HTML), "rows")
    text = plain_text(sections)
    part1()
    part2(sections, text)
    part3(sections, text)
    part4(text)
    part5(sections)

    if args.no_llm:
        return
    try:
        models = http_json("/api/tags", timeout=5).get("models", [])
    except (urllib.error.URLError, TimeoutError, OSError):
        print("\n[!] Ollama not reachable — skipping Part 6.")
        return
    emb = args.embed_model or next((m["name"] for m in models
                                    if any(h in m["name"].lower() for h in EMBED_HINTS)), None)
    if not emb:
        print("\n[!] No embedding model installed — `ollama pull nomic-embed-text`, then re-run Part 6.")
        return
    try:
        part6(sections, text, emb)
    except (urllib.error.URLError, TimeoutError, OSError, KeyError) as e:
        print(f"\n[!] Part 6 failed: {e}")


if __name__ == "__main__":
    main()
