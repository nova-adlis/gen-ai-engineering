#!/usr/bin/env python3
"""
Lab W1-D4: Transformer Attention from Scratch
=============================================

OBJECTIVE
---------
Implement the core operation of every LLM — scaled dot-product attention — in
~15 lines of pure Python, then use it to see four ideas:

  Part 1  Attention weights: how a token ("it") decides which other tokens to
          read from, and what a CAUSAL MASK changes.
  Part 2  Why positional information is needed: plain attention is blind to
          word order.
  Part 3  Multi-head attention: several independent "views" over the same text.
  Part 4  The cost side: attention matrix growth (n^2), KV-cache memory, and
          model-weight memory (will it fit on your Mac?).

WHAT YOU SHOULD LEARN
---------------------
* Attention(Q, K, V) = softmax(Q K^T / sqrt(d_k)) V
    Q (query)  = what this token is looking for
    K (key)    = what each token offers/advertises
    V (value)  = the information each token passes on if selected
* Each row of the weight matrix sums to 1: output = weighted average of Values.
* Decoder-only LLMs use a causal mask: token i may only look at tokens <= i.
* Without positional encoding, shuffling the input just shuffles the output.
* Memory, not just compute, limits long contexts (the KV cache).

NOTE: Q/K/V in Part 1 are HAND-CRAFTED for teaching. In a real model they are
produced by learned matrices W_q, W_k, W_v applied to the token embeddings.

TECHNOLOGIES
------------
Python 3.9+ standard library only. No GPU, no Ollama needed.

USAGE
-----
    python3 attention_lab.py
"""

import math
import random

NEG_INF = float("-inf")


# ---------------------------------------------------------------------------
# Core math helpers (lists of lists = matrices)
# ---------------------------------------------------------------------------
def dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def softmax(xs):
    """Turn scores into probabilities that sum to 1. Subtract max for stability."""
    m = max(xs)
    exps = [math.exp(x - m) for x in xs]  # exp(-inf) == 0.0 -> masked positions vanish
    total = sum(exps)
    return [e / total for e in exps]


def matmul(a, b):
    bt = list(zip(*b))
    return [[dot(row, col) for col in bt] for row in a]


def attention(Q, K, V, causal=False):
    """
    Scaled dot-product attention.

    scores[i][j] = (Q[i] . K[j]) / sqrt(d_k)
      - dividing by sqrt(d_k) keeps scores from growing with dimension; otherwise
        softmax saturates (one weight ~1, rest ~0) and gradients vanish.
    causal=True hides future tokens (j > i) by setting their score to -inf,
      which softmax turns into weight 0.
    Returns (weights, output).
    """
    d_k = len(K[0])
    weights = []
    for i, q in enumerate(Q):
        scores = [dot(q, k) / math.sqrt(d_k) for k in K]
        if causal:
            scores = [s if j <= i else NEG_INF for j, s in enumerate(scores)]
        weights.append(softmax(scores))
    return weights, matmul(weights, V)


def heat(w):
    """Render a weight in [0,1] as a shaded block."""
    return " ░▒▓█"[min(4, int(w * 5))] * 2


def show_weights(tokens, weights):
    width = max(len(t) for t in tokens)
    print(" " * (width + 2) + " ".join(f"{t[:5]:<5}" for t in tokens))
    for t, row in zip(tokens, weights):
        cells = " ".join(f"{w:4.2f}" + heat(w)[0] for w in row)
        print(f"{t:<{width}}  {cells}")


# ---------------------------------------------------------------------------
# PART 1 — Attention weights and the causal mask
# ---------------------------------------------------------------------------
def part1():
    print("=" * 72)
    print("PART 1 — Which tokens does 'it' attend to?")
    print("=" * 72)
    tokens = ["animal", "crossed", "street", "because", "it"]
    # Key dims: [animate-noun, inanimate-noun, other]
    K = [[1, 0, 0], [0, 0, 1], [0, 1, 0], [0, 0, 1], [0.2, 0.2, 0]]
    # Each token mostly looks at itself ...
    Q = [[2 * x for x in k] for k in K]
    # ... except 'it', whose query says: "I am looking for an ANIMATE noun".
    Q[4] = [3.0, 0.5, 0.0]
    V = [[1, 0], [0, 1], [0.5, 0.5], [0, 1], [0.3, 0.3]]  # what each token passes on

    w, out = attention(Q, K, V, causal=False)
    print("\nBidirectional attention (like BERT): every token sees all tokens")
    show_weights(tokens, w)
    print(f"-> 'it' puts {w[4][0]:.0%} of its attention on 'animal' (its referent) and")
    print(f"   only {w[4][2]:.0%} on 'street'. Output for 'it' = weighted mix of Values: "
          f"{[round(x, 2) for x in out[4]]}")

    w, _ = attention(Q, K, V, causal=True)
    print("\nCausal attention (like GPT/Llama/Claude): token i sees only tokens <= i")
    show_weights(tokens, w)
    print("-> Upper triangle is exactly 0.00: no peeking at the future. This is what")
    print("   makes next-token prediction a valid training task, and what makes")
    print("   generation sequential.")


# ---------------------------------------------------------------------------
# PART 2 — Order blindness and positional encoding
# ---------------------------------------------------------------------------
def positional_encoding(n_positions, dim):
    """
    Sinusoidal encoding from 'Attention Is All You Need':
      PE[pos, 2i]   = sin(pos / 10000^(2i/dim))
      PE[pos, 2i+1] = cos(pos / 10000^(2i/dim))
    Each position gets a unique pattern. (Modern LLMs mostly use RoPE, which
    injects position inside attention; the 'why' is identical.)
    """
    pe = []
    for pos in range(n_positions):
        row = []
        for i in range(dim):
            angle = pos / (10000 ** ((i - i % 2) / dim))
            row.append(math.sin(angle) if i % 2 == 0 else math.cos(angle))
        pe.append(row)
    return pe


def part2():
    print("\n" + "=" * 72)
    print("PART 2 — Attention alone cannot see word order")
    print("=" * 72)
    rng = random.Random(0)
    words = ["dog", "bites", "man"]
    emb = {w: [rng.uniform(-1, 1) for _ in range(4)] for w in words}  # fake embeddings

    def self_attn(order, add_pos):
        X = [emb[w][:] for w in order]
        if add_pos:
            pe = positional_encoding(len(order), 4)
            X = [[x + p for x, p in zip(row, pe[i])] for i, row in enumerate(X)]
        _, out = attention(X, X, X)  # self-attention: Q = K = V = X
        return {w: out[i] for i, w in enumerate(order)}

    def same(a, b):
        return all(abs(x - y) < 1e-9 for w in a for x, y in zip(a[w], b[w]))

    a, b = ["dog", "bites", "man"], ["man", "bites", "dog"]
    print(f"Without positions: output for each word identical in '{' '.join(a)}' and "
          f"'{' '.join(b)}'? -> {same(self_attn(a, False), self_attn(b, False))}")
    print(f"With positions   : identical?                                            "
          f"-> {same(self_attn(a, True), self_attn(b, True))}")
    print("\nSo 'dog bites man' and 'man bites dog' would look the same without")
    print("positional information. Position must be injected explicitly.")
    print("\nSinusoidal encodings (positions 0-3, first 6 dims):")
    for pos, row in enumerate(positional_encoding(4, 6)):
        print(f"  pos {pos}: " + " ".join(f"{x:+.2f}" for x in row))


# ---------------------------------------------------------------------------
# PART 3 — Multi-head attention
# ---------------------------------------------------------------------------
def part3():
    print("\n" + "=" * 72)
    print("PART 3 — Multi-head attention")
    print("=" * 72)
    rng = random.Random(7)
    tokens = ["the", "cat", "sat", "down"]
    d_model, n_heads = 8, 2
    d_head = d_model // n_heads
    X = [[rng.uniform(-1, 1) for _ in range(d_model)] for _ in tokens]

    def rand_matrix(r, c):
        return [[rng.uniform(-1, 1) for _ in range(c)] for _ in range(r)]

    print(f"d_model={d_model}, heads={n_heads}, d_head={d_head} (d_model / heads)")
    print("Each head has its OWN W_q, W_k, W_v, so it learns its own notion of")
    print("'relevance'. Outputs of all heads are concatenated, then mixed by W_o.\n")
    head_outputs = []
    for h in range(n_heads):
        Wq, Wk, Wv = (rand_matrix(d_model, d_head) for _ in range(3))
        Q, K, V = matmul(X, Wq), matmul(X, Wk), matmul(X, Wv)
        w, out = attention(Q, K, V, causal=True)
        head_outputs.append(out)
        print(f"Head {h} attention row for last token '{tokens[-1]}': "
              + " ".join(f"{t}={x:.2f}" for t, x in zip(tokens, w[-1])))
    concat = [sum((head_outputs[h][i] for h in range(n_heads)), []) for i in range(len(tokens))]
    print(f"\nConcatenated output per token has {len(concat[0])} numbers "
          f"(= d_model), ready for W_o and the feed-forward layer.")
    print("Different heads attend differently -> different 'views' of the sentence.")


# ---------------------------------------------------------------------------
# PART 4 — Cost: attention matrix, KV cache, and weight memory
# ---------------------------------------------------------------------------
def part4():
    print("\n" + "=" * 72)
    print("PART 4 — Memory and compute (a Llama-3-8B-like configuration)")
    print("=" * 72)
    layers, kv_heads, head_dim, bytes_per = 32, 8, 128, 2  # fp16/bf16
    GiB = 1024 ** 3

    print("\nAttention score matrix grows with n^2 (per head, per layer):")
    for n in (1_000, 8_000, 128_000):
        print(f"  n={n:>7,}: {n * n:>18,} scores   ({n * n / (1_000 ** 2):>10,.0f}x the 1K case)")

    def kv_per_token(kv_heads_):
        # K and V (x2), for every layer, every KV head, every head dimension.
        return 2 * layers * kv_heads_ * head_dim * bytes_per

    print("\nKV cache = 2 (K and V) x layers x kv_heads x head_dim x bytes, PER TOKEN")
    for label, kvh in (("GQA (8 KV heads, as in Llama 3)", 8), ("Full MHA (32 KV heads)", 32)):
        per_tok = kv_per_token(kvh)
        print(f"  {label}: {per_tok / 1024:.0f} KiB/token")
        for ctx in (8_192, 131_072):
            print(f"      context {ctx:>7,}: {per_tok * ctx / GiB:>6.1f} GiB per sequence")
    print("  -> Grouped-query attention (GQA) shrinks the cache 4x here.")
    print("  -> 10 concurrent users x 128K context x GQA =",
          f"{10 * kv_per_token(8) * 131_072 / GiB:.0f} GiB of KV cache alone.")

    print("\nWeight memory = parameters x bytes per parameter (your M1 Pro has 32 GB):")
    for params_b in (3, 8, 70):
        row = []
        for label, b in (("fp16", 2.0), ("8-bit", 1.0), ("4-bit", 0.5)):
            row.append(f"{label}: {params_b * b:>5.1f} GB")
        print(f"  {params_b:>3}B params -> " + "   ".join(row))
    print("  (+ KV cache + runtime overhead; unified memory is shared with macOS.)")


def main():
    part1()
    part2()
    part3()
    part4()


if __name__ == "__main__":
    main()
