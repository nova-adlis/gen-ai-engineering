# `attention_lab.py` — Explained

A walkthrough of `labs/week1-day4/attention_lab.py`: what each function does, and the
transformer concepts behind it. The script is pure Python (`math`, `random` only) and
runs with `python3 attention_lab.py`.

---

## 1. The big idea: scaled dot-product attention

Every transformer layer answers one question for every token: *"which other tokens
should I read information from, and how much?"* The formula is

```
Attention(Q, K, V) = softmax(Q · Kᵀ / √d_k) · V
```

| Symbol | Role | Intuition |
|---|---|---|
| **Q** (query) | one row per token | "what am I looking for?" |
| **K** (key) | one row per token | "what do I advertise / offer?" |
| **V** (value) | one row per token | "what information do I hand over if selected?" |
| **d_k** | width of a key vector | used for the `√d_k` scaling |

Step by step:

1. `Q · Kᵀ` — dot product of every query with every key → an `n × n` matrix of
   *relevance scores*. A big score means "this key matches what I'm looking for".
2. `/ √d_k` — scale down. Dot products grow with vector length; without scaling the
   softmax saturates (one weight ≈ 1, rest ≈ 0) and gradients vanish during training.
3. `softmax` row-wise — turn each row of scores into a probability distribution that
   sums to 1. These are the **attention weights**.
4. `· V` — each token's output is a *weighted average of the value vectors*, where the
   weights come from step 3.

In a real model, `Q`, `K`, `V` are not hand-written; they are produced by learned
matrices: `Q = X·W_q`, `K = X·W_k`, `V = X·W_v`, where `X` is the token embeddings.
Part 1 hand-crafts them for teaching; Part 3 uses (random) `W` matrices like a real model.

---

## 2. Function-by-function

### Core math helpers (matrices are plain lists of lists)

#### `dot(a, b)`
Dot product of two vectors: `sum(x*y)`. The atomic operation behind everything else —
a similarity measure between a query and a key.

#### `softmax(xs)`
Converts a list of raw scores into probabilities that sum to 1:
`exp(x_i − max) / Σ exp(x_j − max)`.

- Subtracting the max is a numerical-stability trick (prevents `exp` overflow; the
  result is mathematically identical).
- Crucially for the causal mask: `exp(-inf) == 0.0`, so any score set to `-inf`
  receives **exactly zero** weight.

#### `matmul(a, b)`
Matrix multiplication. `zip(*b)` transposes `b` so each output cell is `dot(row, col)`.
Used for `weights · V` and for `X · W` projections in Part 3.

#### `attention(Q, K, V, causal=False)`
The heart of the lab (the formula above, in ~8 lines):

```python
d_k = len(K[0])
for i, q in enumerate(Q):
    scores = [dot(q, k) / math.sqrt(d_k) for k in K]      # Q·Kᵀ / √d_k  (row i)
    if causal:
        scores = [s if j <= i else NEG_INF for j, s in enumerate(scores)]
    weights.append(softmax(scores))
return weights, matmul(weights, V)                         # softmax(...)·V
```

- Returns **both** the weight matrix (for visualisation) and the output.
- `causal=True` replaces every score where `j > i` (a *future* token) with `-inf`
  before the softmax, so token `i` can only attend to tokens `0..i`.

#### `heat(w)`
Maps a weight in `[0, 1]` to a shade block (`" ░▒▓█"`) — a tiny ASCII heat-map.

#### `show_weights(tokens, weights)`
Pretty-prints the `n × n` attention matrix with token labels on both axes, each cell
showing the numeric weight plus a shade character. Rows = queries ("who is looking"),
columns = keys ("who is being looked at"). **Each row sums to 1.**

---

### Part 1 — `part1()`: attention weights and the causal mask

**Concept:** coreference. In *"the animal crossed the street because it ..."*, the
token `it` should "look at" `animal`.

Setup:
- Key dimensions mean `[animate-noun, inanimate-noun, other]`. `animal = [1,0,0]`,
  `street = [0,1,0]`, verbs/conjunctions = `[0,0,1]`.
- `Q = 2 * K` — by default every token mostly matches *itself*.
- `Q[4]` (for `it`) is overridden to `[3.0, 0.5, 0.0]`: *"I'm looking for an animate
  noun"*. Its dot product with `animal`'s key is high, with `street`'s key is low.
- `V` is a 2-D vector per token (the payload passed along).

Run 1 — **bidirectional** (`causal=False`, BERT-style): every token sees every token.
Output shows `it` placing 54 % of its weight on `animal` and only 13 % on `street`.
Its output `[0.65, 0.3]` is a weighted mix of the value vectors, dominated by
`animal`'s `[1, 0]`.

Run 2 — **causal** (`causal=True`, GPT/Llama/Claude-style): the upper triangle of the
matrix is exactly `0.00`. `animal` (position 0) can only see itself → weight `1.00`.

Why it matters:
- Causal masking is what makes **next-token prediction** a legitimate training
  objective — the model can't cheat by peeking at the answer.
- It is also why generation is **sequential**: each new token depends only on the
  past, so it can be appended without recomputing previous tokens (see KV cache, Part 4).

---

### Part 2 — `positional_encoding()` and `part2()`: order blindness

**Concept:** attention is a *set* operation. It computes pairwise similarities and
weighted averages — nothing in the formula knows that token 0 comes before token 1.
Permute the inputs and you simply permute the outputs. So *"dog bites man"* and
*"man bites dog"* produce identical per-word outputs.

#### `positional_encoding(n_positions, dim)`
Implements the sinusoidal scheme from *Attention Is All You Need*:

```
PE[pos, 2i]   = sin(pos / 10000^(2i/dim))
PE[pos, 2i+1] = cos(pos / 10000^(2i/dim))
```

The expression `(i - i % 2)` rounds `i` down to the even index `2i`, so each
sin/cos pair shares a frequency. Low dimensions oscillate fast, high dimensions
slowly — every position gets a unique fingerprint, and relative offsets become
linear functions of the encodings. (Modern LLMs mostly use **RoPE**, which rotates
Q and K inside attention instead of adding to the embeddings; the *motivation* is
the same.)

#### `part2()`
- Builds fake 4-D embeddings for `dog`, `bites`, `man` with a seeded RNG.
- Inner helper `self_attn(order, add_pos)` runs **self-attention** (`Q = K = V = X`),
  optionally adding the positional encoding to `X` first, and returns a
  `{word: output_vector}` map.
- Inner helper `same(a, b)` compares the two maps element-wise.

Result: without positions → `True` (outputs identical regardless of order); with
positions → `False`. Then prints the first 6 dims of PE for positions 0–3 so you can
see the distinct patterns.

---

### Part 3 — `part3()`: multi-head attention

**Concept:** one attention pattern = one notion of "relevance". Real sentences need
several at once (syntax, coreference, nearby context, …). Multi-head attention runs
`h` independent attention operations in parallel, each with its own learned
`W_q, W_k, W_v`, over narrower `d_head = d_model / h` sub-spaces, and concatenates
the results.

What the code does:
- `d_model=8`, `n_heads=2` → `d_head=4`.
- Random token embeddings `X` (4 tokens × 8) and, per head, random projection
  matrices `Wq, Wk, Wv` of shape `8 × 4` (via inner helper `rand_matrix`).
- Per head: `Q, K, V = X·Wq, X·Wk, X·Wv`, then `attention(..., causal=True)`.
- Prints the attention row for the last token `down` for each head — the two rows
  differ (e.g. head 0: `sat=0.65`, head 1: `sat=0.54, down=0.44`), demonstrating
  different "views".
- `concat` glues the head outputs per token back into 8 numbers (`= d_model`), which
  in a real model would then pass through `W_o` and the feed-forward layer.

Note: the weights here are random, so the heads are not *meaningfully* different —
the point is structural: independent parameters → independent attention patterns.

---

### Part 4 — `part4()`: the cost side (Llama-3-8B-like numbers)

**Concept:** attention's power comes at a price that scales with context length, and
in practice **memory** is the binding constraint, not just FLOPs.

Configuration used: 32 layers, 8 KV heads, head_dim 128, 2 bytes per value (fp16/bf16).

1. **Score matrix is O(n²)** per head per layer: 1K tokens → 1 M scores;
   128K tokens → 16.4 B scores (16,384× more). This is why long context is expensive
   and why techniques like FlashAttention (never materialising the full matrix) exist.

2. **KV cache.** During generation, each new token needs the K and V vectors of *all*
   previous tokens. Recomputing them is wasteful, so they're cached. Inner helper
   `kv_per_token(kv_heads)` computes:

   ```
   2 (K and V) × layers × kv_heads × head_dim × bytes_per_value
   ```

   - GQA (8 KV heads, Llama 3): **128 KiB/token** → 1 GiB at 8K context, 16 GiB at 128K.
   - Full MHA (32 KV heads): **512 KiB/token** → 4 GiB / 64 GiB.
   - **Grouped-Query Attention** lets several query heads share one K/V head, cutting
     the cache 4× here. Ten concurrent 128K-context users still need ~160 GiB of KV
     cache alone — this is the real reason serving long contexts is hard.

3. **Weight memory** = parameters × bytes/parameter. The table shows 3B/8B/70B models
   at fp16 (2 B), 8-bit (1 B), 4-bit (0.5 B). On a 32 GB M1 Pro: 8B fp16 (16 GB) fits,
   70B needs 4-bit (35 GB) and still doesn't — and that's *before* KV cache and OS
   overhead. This is why local inference relies on quantisation.

---

### `main()`
Runs `part1()` → `part4()` in order.

---

## 3. Key takeaways (cheat sheet)

| Idea | One-liner |
|---|---|
| Attention | `softmax(QKᵀ/√d_k)·V` — a learned, content-based weighted average |
| Q / K / V | looking-for / advertising / payload |
| Rows sum to 1 | output is always a convex mix of value vectors |
| `√d_k` scaling | keeps softmax from saturating as dimension grows |
| Causal mask | `-inf` above the diagonal → zero weight on future tokens; enables next-token training and autoregressive generation |
| Positional encoding | attention is permutation-equivariant; order must be injected (sinusoidal, learned, or RoPE) |
| Multi-head | `h` parallel attentions over `d_model/h` sub-spaces, concatenated, then `W_o` |
| n² scores | compute/memory of the score matrix grows quadratically with context |
| KV cache | `2 × layers × kv_heads × head_dim × bytes` per token; GQA shrinks it |
| Weight memory | params × bytes; quantisation is what makes large models fit locally |
