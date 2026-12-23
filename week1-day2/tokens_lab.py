#!/usr/bin/env python3
"""
Lab W1-D2: Tokens, Tokenization and Context Windows
====================================================

OBJECTIVE
---------
Make tokens tangible. You will:

  Part 1  Build a tiny Byte-Pair-Encoding (BPE) tokenizer from scratch and watch
          it learn sub-word units from a corpus.
  Part 2  Turn token counts into money and context-window budgets.
  Part 3  (needs Ollama) Measure REAL token counts of different kinds of text
          and see that English, code, numbers and other languages tokenize very
          differently.

WHAT YOU SHOULD LEARN
---------------------
* Models never see characters or words — they see integer token IDs.
* BPE starts from characters and repeatedly merges the most frequent adjacent
  pair, so common words become 1 token and rare words split into pieces.
* Cost, latency and the context window are all measured in TOKENS, not words.
* Token counts differ by tokenizer: you cannot reuse one model's count for
  another model's bill.

ARCHITECTURE
------------
    corpus ──> train_bpe() ──> merge rules ──> bpe_encode(word) ──> pieces
    token counts ──> cost_usd() / fits_in_context()
    text samples ──> Ollama /api/generate (raw, num_predict=1) ──> prompt_eval_count

TECHNOLOGIES
------------
Python 3.9+ standard library only. Ollama optional for Part 3.

USAGE
-----
    python3 tokens_lab.py --no-llm
    python3 tokens_lab.py                    # + Part 3 with first installed model
    python3 tokens_lab.py --model llama3.2
"""

import argparse
import json
import urllib.error
import urllib.request
from collections import Counter

OLLAMA_URL = "http://localhost:11434"

# ---------------------------------------------------------------------------
# PART 1 — A miniature BPE tokenizer
# ---------------------------------------------------------------------------
END = "</w>"  # marks the end of a word so "est" inside a word != "est" at its end


def train_bpe(corpus, num_merges):
    """
    Learn BPE merge rules.

    1. Split every word into characters (+ END marker).
    2. Count each adjacent symbol pair, weighted by word frequency.
    3. Merge the most frequent pair into one new symbol. Repeat num_merges times.

    Returns the ordered list of merges. ORDER MATTERS: it is the tokenizer.
    """
    word_freq = Counter(corpus.split())
    vocab = {tuple(w) + (END,): f for w, f in word_freq.items()}
    merges = []
    for _c in range(num_merges):

        pairs = Counter()
        for symbols, freq in vocab.items():
            for a, b in zip(symbols, symbols[1:]):
                pairs[(a, b)] += freq
        if not pairs:
            break
        best = max(pairs, key=pairs.get)  # ties -> first seen (deterministic)
        
        merges.append(best)
        new_vocab = {}
        for symbols, freq in vocab.items():
            out, i = [], 0
            while i < len(symbols):
                if i < len(symbols) - 1 and (symbols[i], symbols[i + 1]) == best:
                    out.append(symbols[i] + symbols[i + 1])
                    i += 2
                else:
                    out.append(symbols[i])
                    i += 1
            new_vocab[tuple(out)] = freq
        vocab = new_vocab
    return merges


def bpe_encode(word, merges):
    """Tokenize ONE word by replaying the learned merges in order."""
    symbols = list(word) + [END]
    for a, b in merges:
        i = 0
        while i < len(symbols) - 1:
            if symbols[i] == a and symbols[i + 1] == b:
                symbols[i : i + 2] = [a + b]
            else:
                i += 1
    return symbols


def part1():
    print("=" * 70)
    print("PART 1 — Mini BPE tokenizer")
    print("=" * 70)
    corpus = ("low " * 5 + "lower " * 2 + "newest " * 6 + "widest " * 3).strip()
    print(f"Training corpus: {corpus}\n")
    merges = train_bpe(corpus, num_merges=10)

    print("Learned merges, in order (each becomes a vocabulary entry):")
    for n, (a, b) in enumerate(merges, 1):
        print(f"  {n:>2}. {a!r} + {b!r} -> {a + b!r}")

    print("\nTokenizing words (END marker shown as </w>):")
    for word in ["low", "lower", "newest", "widest", "lowest", "wider", "xyz"]:
        note = ""
        if word not in corpus.split():
            note = "   <- never seen in training"
        print(f"  {word:<8} -> {bpe_encode(word, merges)}{note}")
    print(
        "\nNotice: 'lowest' was never seen, yet it is representable ('low' + 'est</w>')."
    )
    print("'xyz' falls back to single characters — BPE never hits an <unknown word>.")


# ---------------------------------------------------------------------------
# PART 2 — Token economics and context budgets
# ---------------------------------------------------------------------------
def rough_tokens(text):
    """Rule of thumb for English: ~4 characters per token (~0.75 words)."""
    return max(1, round(len(text) / 4))


def cost_usd(input_tokens, output_tokens, in_per_m, out_per_m):
    """Prices are quoted per MILLION tokens; output usually costs more than input."""
    return input_tokens / 1e6 * in_per_m + output_tokens / 1e6 * out_per_m


def fits_in_context(input_tokens, max_output_tokens, context_window):
    """The window must hold the prompt AND the reply: input + output <= window."""
    return input_tokens + max_output_tokens <= context_window


def part2():
    print("\n" + "=" * 70)
    print("PART 2 — Cost and context budget")
    print("=" * 70)
    # PLACEHOLDER prices (USD per 1M tokens). Replace with your provider's real
    # current prices — never trust numbers in a tutorial.
    in_price, out_price = 3.00, 15.00
    prompt = "Summarize the following support ticket in one sentence. " * 20
    in_tok = rough_tokens(prompt)
    out_tok = 200
    per_call = cost_usd(in_tok, out_tok, in_price, out_price)
    print(f"Prompt ~{in_tok} tokens, reply ~{out_tok} tokens")
    print(
        f"Cost per call : ${per_call:.6f}  (placeholder prices {in_price}/{out_price} per 1M)"
    )
    print(f"Cost per 1M calls: ${per_call * 1_000_000:,.0f}")

    print("\nRAG-style prompt: 20 chunks x 500 tokens + 300-token question")
    rag_in = 20 * 500 + 300
    for window in (4_096, 8_192, 128_000):
        print(window)
        ok = fits_in_context(rag_in, 1_000, window)
        print(
            f"  window={window:>7,}: needs {rag_in + 1_000:,} -> {'fits' if ok else 'DOES NOT FIT'}"
        )


# ---------------------------------------------------------------------------
# PART 3 — Real token counts via Ollama
# ---------------------------------------------------------------------------
SAMPLES = {
    "English prose": "The quick brown fox jumps over the lazy dog near the river bank.",
    "Python code": "def add(a, b):\n    return a + b\n\nprint(add(2, 3))",
    "Numbers": "3141592653589793238462643383279502884197",
    "French": "Le renard brun rapide saute par-dessus le chien paresseux près de la rivière.",
    "Arabic": "الثعلب البني السريع يقفز فوق الكلب الكسول بالقرب من النهر.",
    "Emoji": "🙂🙂🙂🚀🚀🚀🔥🔥🔥",
    "Rare word": "Pneumonoultramicroscopicsilicovolcanoconiosis",
}


def ollama_models():
    try:
        with urllib.request.urlopen(f"{OLLAMA_URL}/api/tags", timeout=5) as r:
            return [m["name"] for m in json.load(r).get("models", [])]
    except (urllib.error.URLError, TimeoutError, OSError):
        return []


def count_tokens(text, model):
    """
    Ask Ollama to evaluate the prompt and generate 1 token. The response's
    `prompt_eval_count` is the number of tokens in OUR prompt.
    raw=True skips the chat template so the count is just our text.
    Caveat: if Ollama reused a cached prompt, the field can be missing -> None.
    """
    body = json.dumps(
        {
            "model": model,
            "prompt": text,
            "raw": True,
            "stream": False,
            "options": {"num_predict": 1, "temperature": 0},
        }
    ).encode()
    req = urllib.request.Request(
        f"{OLLAMA_URL}/api/generate", body, {"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=120) as r:
        return json.load(r).get("prompt_eval_count")


def part3(model):
    print("\n" + "=" * 70)
    print(f"PART 3 — Real token counts with '{model}'")
    print("=" * 70)
    print(f"{'sample':<14} {'chars':>5} {'words':>5} {'tokens':>6} {'chars/tok':>9}")
    print("-" * 46)
    for name, text in SAMPLES.items():
        print("-" * 46)
        print(name, text)
        print("-" * 46)
        n = count_tokens(text, model)
        if n:
            print(
                f"{name:<14} {len(text):>5} {len(text.split()):>5} {n:>6} {len(text) / n:>9.2f}"
            )
        else:
            print(
                f"{name:<14} {len(text):>5} {len(text.split()):>5}    n/a (cached; re-run)"
            )
    print("\nCompare 'chars/tok': English ~4, but numbers, non-Latin scripts and emoji")
    print("are far lower -> the same meaning costs MORE tokens (and more money).")


def main():
    ap = argparse.ArgumentParser(description="Tokens lab")
    ap.add_argument("--no-llm", action="store_true", help="skip Part 3 (Ollama)")
    ap.add_argument("--model", help="Ollama model name (default: first installed)")
    args = ap.parse_args()

    part1()
    part2()
    
    if args.no_llm:
        return
    models = ollama_models()
    
    print(models)
    
    if not models:
        print(
            "\n[!] Ollama not reachable (is `ollama serve` running?). Skipping Part 3."
        )
        return
    part3(args.model or models[0])


if __name__ == "__main__":
    main()
