#!/usr/bin/env python3
"""
Lab W5-D2: Supervised fine-tuning (SFT), instruction tuning and domain adaptation
=================================================================================

OBJECTIVE
---------
SFT trains a model on (conversation -> ideal assistant reply) examples. Most SFT failures are not about the
optimiser: they come from the DATA FORMAT (wrong chat template, no stop token, bad rows), from WHICH TOKENS ARE
TRAINED (loss on the prompt vs. on the reply), from HYPER-PARAMETERS (learning rate, epochs) and from what the new
training does to everything else the model knew. This lab lets you see each effect in a small, fast setting.

  Part 1  Formats and validation    chat templates, the prefix property, a dataset validator tested on planted defects
  Part 2  Loss masking, stop token  how much of the loss is on the reply, truncation policies, why EOS must be trained
  Part 3  Hyper-parameters          learning rate, epochs, data size, label noise, early stopping, fair evaluation (toy)
  Part 4  Domain adaptation         tokenizer fragmentation of domain terms; domain vs. general loss and replay (toy)
  Part 5  (Ollama, optional)        a REAL model: what happens when the prompt template is wrong

WHAT YOU SHOULD LEARN
---------------------
* A training example must be rendered with EXACTLY the template used at inference, and the training string must
  start with the inference prompt ('prefix property').
* Train on the reply tokens (and the end-of-turn token), not on the prompt. If the stop token is not in the loss,
  the model does not learn to stop.
* Truncating the END of a long example silently removes the answer and its stop token.
* Training loss always falls; what matters is validation loss and the task metric. More epochs and higher learning
  rates fit label noise. Early stopping and a held-out set are part of the method, not extras.
* Domain adaptation is a trade-off: domain loss falls, general loss can rise; mixing general data ('replay') and
  smaller updates reduce the damage.

HONESTY NOTE
------------
Parts 1 and 2 are exact computations on small data I wrote (a simplified tokenizer, simplified templates: real
templates live in the model's tokenizer configuration or the Ollama TEMPLATE). Part 2's stop-token demo uses a
bigram model as a stand-in for a language model. Part 3 uses a softmax regression on bag-of-words features as a
stand-in for fine-tuning: the SHAPES of the curves (loss vs. epochs, vs. learning rate, vs. data size) are what
carry over, not the numbers, and real learning rates for LLMs are very different. Part 4 uses a toy tokenizer
trained on ~200 words and a count-based bigram model in which 'fine-tuning' means up-weighting domain counts.
Part 5 uses a real model; I could only test its plumbing against an in-process stand-in, so your run is the first
real measurement.

USAGE
-----
    python3 sft_lab.py --no-llm
    python3 sft_lab.py                          # + Part 5 (smallest installed chat model)
    python3 sft_lab.py --gen-model qwen2.5:7b
"""

import argparse
import json
import math
import os
import random
import re
import urllib.error
import urllib.request
from collections import Counter, defaultdict

OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://localhost:11434")


def banner(t):
    print("\n" + "=" * 100 + f"\n{t}\n" + "=" * 100)


def wilson(k, n, z=1.96):
    """95% Wilson interval for a proportion k/n."""
    if n == 0:
        return 0.0, 0.0
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (c - h) / d, (c + h) / d


def paired_bootstrap(a, b, iters=2000, seed=0):
    """95% interval for mean(b) - mean(a) over paired 0/1 outcomes (resample the examples, keep the pairing)."""
    rng = random.Random(seed)
    n = len(a)
    diffs = []
    for _ in range(iters):
        idx = [rng.randrange(n) for _ in range(n)]
        diffs.append(sum(b[i] - a[i] for i in idx) / n)
    diffs.sort()
    return diffs[int(0.025 * iters)], diffs[int(0.975 * iters)]


def sign_test_p(a, b):
    """Exact two-sided sign test on the discordant pairs of paired 0/1 outcomes."""
    wins = sum(1 for x, y in zip(a, b) if y > x)
    losses = sum(1 for x, y in zip(a, b) if y < x)
    n = wins + losses
    if n == 0:
        return 1.0
    k = min(wins, losses)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def pseudo_words(seed, n):
    """n distinct made-up words (stand-ins for topic words), deterministic."""
    rng = random.Random(seed)
    cons, vows = "bdfgklmnprstvz", "aeiou"
    out = set()
    while len(out) < n:
        out.add("".join(rng.choice(cons) + rng.choice(vows) for _ in range(rng.choice((2, 3)))))
    return sorted(out)


# ---------------------------------------------------------------------------
# PART 1 — chat templates, the prefix property, dataset validation
# ---------------------------------------------------------------------------
CONV = [
    {"role": "system", "content": "You are a concise support assistant."},
    {"role": "user", "content": "How do I reset my password?"},
    {"role": "assistant", "content": "Open Settings, choose Security, then select Reset password."},
    {"role": "user", "content": "And if I lost my phone?"},
    {"role": "assistant", "content": "Use a backup code, or contact support to verify your identity."},
]


def render_chatml(msgs, gen=False):
    """ChatML-style (used by many models). gen=True ends with the open assistant header: the INFERENCE prompt."""
    s = "".join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in msgs)
    return s + ("<|im_start|>assistant\n" if gen else "")


def render_inst(msgs, gen=False):
    """[INST]-style (Llama-2 / Mistral family, simplified): the system text is folded into the first user turn."""
    sys_txt, out, first = "", "", True
    for m in msgs:
        if m["role"] == "system":
            sys_txt = f"<<SYS>>\n{m['content']}\n<</SYS>>\n\n"
        elif m["role"] == "user":
            out += f"<s>[INST] {sys_txt if first else ''}{m['content']} [/INST]"
            first = False
        else:
            out += f" {m['content']} </s>"
    return out


def render_alpaca(msgs, gen=False):
    """Alpaca-style single turn (last user/assistant pair). NOTE: the classic format has no end-of-turn marker."""
    user = [m for m in msgs if m["role"] == "user"][-1]["content"]
    s = ("Below is an instruction that describes a task. Write a response that appropriately completes the request."
         f"\n\n### Instruction:\n{user}\n\n### Response:\n")
    if not gen and msgs[-1]["role"] == "assistant":
        s += msgs[-1]["content"]
    return s


RENDERERS = {"chatml": render_chatml, "inst": render_inst, "alpaca": render_alpaca}


def prefix_ok(render, msgs):
    """The training string for the full conversation must START WITH the inference prompt of the same conversation."""
    return render(msgs).startswith(render(msgs[:-1], gen=True))


CLEAN_QA = [
    ("How do I reset my password?", "Open Settings, choose Security, then select Reset password."),
    ("What are your support hours?", "Support is available Monday to Friday, 9:00 to 17:00 CET."),
    ("Can I change my billing email?", "Yes. Go to Billing, click Edit contact, and save the new address."),
    ("How do I export my data?", "Open Account, choose Export data, and we will email you a download link."),
    ("Do you offer annual plans?", "Yes. Annual plans are billed once a year and include two free months."),
    ("How do I delete my account?", "Open Account, choose Delete account, and confirm with your password."),
    ("Where can I find invoices?", "Invoices are listed under Billing, then Invoice history."),
    ("Is two-factor authentication supported?", "Yes. Enable it under Security using an authenticator app."),
    ("How do I add a teammate?", "Open Team, click Invite, enter their email and choose a role."),
    ("Can I pause my subscription?", "Yes. Under Billing choose Pause plan for up to three months."),
    ("What file formats can I upload?", "You can upload PDF, DOCX, TXT and CSV files up to 50 MB."),
    ("How do I contact sales?", "Use the Contact sales form on the pricing page."),
    ("How do I change the interface language?", "Open Settings, choose Language, and pick one from the list."),
    ("Is there a mobile app?", "Yes. The app is available for iOS and Android."),
    ("How long do you keep my data?", "Data is kept while your account is active and deleted within 30 days after closure."),
    ("Can I get a refund?", "Refunds are available within 14 days of purchase from the Billing page."),
]
EVAL_PROMPTS = ["Is there an API rate limit?", "How do I set up single sign-on?", "What is the maximum file size?"]


def qa(q, a, system=None):
    msgs = [{"role": "system", "content": system}] if system else []
    return msgs + [{"role": "user", "content": q}, {"role": "assistant", "content": a}]


SPECIAL_TOKENS = ("<|im_start|>", "<|im_end|>", "[INST]", "[/INST]", "<s>", "</s>", "### Instruction:", "### Response:")
EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+")
PHONE = re.compile(r"\b\d{3}[-. ]\d{3}[-. ]\d{4}\b")
BOILER = re.compile(r"\bas an ai( language)? model\b", re.I)


def norm(s):
    return " ".join(re.sub(r"[^a-z0-9]+", " ", s.lower()).split())


def jacc(a, b):
    a, b = set(norm(a).split()), set(norm(b).split())
    return len(a & b) / len(a | b) if a | b else 0.0


def validate_example(ex, max_chars=4000):
    """Row-level checks -> sorted list of problem codes."""
    probs = set()
    msgs = ex.get("messages")
    if not isinstance(msgs, list) or not msgs:
        return ["NO_MESSAGES"]
    body = msgs[1:] if msgs[0].get("role") == "system" else msgs
    expected = "user"
    for m in msgs:
        role, content = m.get("role"), m.get("content")
        if role not in ("system", "user", "assistant"):
            probs.add("BAD_ROLE")
        if not isinstance(content, str) or not content.strip():
            probs.add("EMPTY")
            continue
        if len(content) > max_chars:
            probs.add("TOO_LONG")
        if any(t in content for t in SPECIAL_TOKENS):
            probs.add("SPECIAL_TOKEN")
        if EMAIL.search(content) or PHONE.search(content):
            probs.add("PII")
        if role == "assistant" and BOILER.search(content):
            probs.add("BOILERPLATE")
    if any(m.get("role") == "system" for m in body):
        probs.add("SYSTEM_POSITION")
    for m in body:
        if m.get("role") in ("user", "assistant"):
            if m["role"] != expected:
                probs.add("ALTERNATION")
            expected = "assistant" if m["role"] == "user" else "user"
    last = msgs[-1]
    if last.get("role") != "assistant":
        probs.add("NO_ASSISTANT_LAST")
    elif isinstance(last.get("content"), str) and len(last["content"]) > 20 and last["content"].rstrip()[-1] not in '.?!)"\'`':
        probs.add("TRUNCATED")
    return sorted(probs)


def validate_dataset(rows, eval_prompts):
    """Row-level + dataset-level checks. Returns {row id: [codes]}; flags the LATER row of a duplicate/conflict pair."""
    report = {r["id"]: validate_example(r) for r in rows}
    seen_full, seen_prompt = {}, {}
    for r in rows:
        msgs = r["messages"] if isinstance(r.get("messages"), list) else []
        users = [m for m in msgs if m.get("role") == "user" and isinstance(m.get("content"), str)]
        asst = [m for m in msgs if m.get("role") == "assistant" and isinstance(m.get("content"), str)]
        if not users:
            continue
        key = norm(" ".join(str(m.get("content")) for m in msgs))
        pkey = norm(users[-1]["content"])
        akey = norm(asst[-1]["content"]) if asst else ""
        if key in seen_full:
            report[r["id"]].append("DUPLICATE")
        elif pkey in seen_prompt and seen_prompt[pkey] != akey:
            report[r["id"]].append("CONFLICT")
        seen_full.setdefault(key, r["id"])
        seen_prompt.setdefault(pkey, akey)
        if any(jacc(users[-1]["content"], ep) >= 0.7 for ep in eval_prompts):
            report[r["id"]].append("LEAK")
    return {k: sorted(set(v)) for k, v in report.items()}


def planted_dataset():
    """16 clean rows + 14 rows each carrying ONE known defect. Returns (rows, {id: planted defect name})."""
    sysmsg = "You are a concise support assistant."
    rows = [{"id": i, "messages": qa(q, a, sysmsg)} for i, (q, a) in enumerate(CLEAN_QA)]
    planted = {}

    def add(name, msgs):
        rid = len(rows)
        rows.append({"id": rid, "messages": msgs})
        planted[rid] = name

    q, a = CLEAN_QA[3]
    add("empty_answer", qa("How do I rotate an API key?", "", sysmsg))
    add("ends_with_user", qa("Where is the status page?", "On status.example.com.", sysmsg) + [{"role": "user", "content": "Thanks"}])
    add("bad_alternation", [{"role": "user", "content": "Hi"}, {"role": "user", "content": "Is anyone there?"},
                            {"role": "assistant", "content": "Yes, how can I help?"}])
    add("bad_role", [{"role": "user", "content": "Hello"}, {"role": "bot", "content": "Hello! How can I help?"}])
    add("too_long", qa("Explain the audit log.", "The audit log records events. " * 200 + "Done.", sysmsg))
    add("special_token", qa("What does <|im_end|> mean in a message?", "It marks the end of a turn.", sysmsg))
    add("pii", qa("Who do I email about invoices?", "Write to anna.meyer@example.com or call 555-123-4567.", sysmsg))
    add("boilerplate", qa("Can you predict my usage?", "As an AI language model, I cannot predict usage.", sysmsg))
    add("truncated", qa("How do I enable audit logging?", "Open Settings, choose Security, then turn on the Audit log toggle and sel", sysmsg))
    add("duplicate", qa(q, a, sysmsg))
    add("conflict", qa(CLEAN_QA[4][0], "No, we only offer monthly plans.", sysmsg))
    add("leak_exact", qa(EVAL_PROMPTS[0], "Yes, 600 requests per minute per key.", sysmsg))
    add("leak_near", qa("How do I set up single sign-on for my team?", "Open Security, choose SSO, and add your identity provider.", sysmsg))
    add("duplicate_2", qa(CLEAN_QA[9][0], CLEAN_QA[9][1], sysmsg))
    return rows, planted


EXPECTED_CODE = {
    "empty_answer": "EMPTY", "ends_with_user": "NO_ASSISTANT_LAST", "bad_alternation": "ALTERNATION", "bad_role": "BAD_ROLE",
    "too_long": "TOO_LONG", "special_token": "SPECIAL_TOKEN", "pii": "PII", "boilerplate": "BOILERPLATE",
    "truncated": "TRUNCATED", "duplicate": "DUPLICATE", "conflict": "CONFLICT", "leak_exact": "LEAK", "leak_near": "LEAK",
    "duplicate_2": "DUPLICATE",
}


def part1():
    banner("PART 1 — Chat templates, the prefix property, and a dataset validator tested on planted defects")
    print("One conversation, three (simplified) templates. repr() shows the newlines.\n")
    for name, fn in RENDERERS.items():
        print(f"[{name}]  training string:\n  {fn(CONV)!r}")
        print(f"[{name}]  inference prompt (what the model must continue):\n  {fn(CONV[:-1], gen=True)!r}\n")
    print("Prefix property (training string starts with the inference prompt):")
    for name, fn in RENDERERS.items():
        print(f"  {name:<8} {prefix_ok(fn, CONV)}")
    train_s = render_chatml(CONV)
    serve_s = render_inst(CONV[:-1], gen=True)
    print("\nMismatch: trained with chatml, served with the [INST] template.")
    print(f"  the model saw during training : {train_s[:70]!r} ...")
    print(f"  the model is given at serving : {serve_s[:70]!r} ...")
    print("  Same words, different control tokens: the model never saw this framing, so behaviour is unpredictable.")
    print(f"  alpaca ends with an end marker: {render_alpaca(CONV).endswith(('</s>', '<|im_end|>'))}  -> the trainer must add EOS itself (Part 2).\n")

    rows, planted = planted_dataset()
    report = validate_dataset(rows, EVAL_PROMPTS)
    print(f"Validator on a dataset of {len(rows)} rows: {len(CLEAN_QA)} clean + {len(planted)} rows with one planted defect each.")
    print("(This tests the CHECKER on defects I planted. It says nothing about how common each defect is in real data.)\n")
    print(f"{'planted defect':<18}{'row':>4}  {'expected code':<18}{'codes found':<30}caught")
    caught = 0
    for rid, name in planted.items():
        found = report[rid]
        ok = EXPECTED_CODE[name] in found
        caught += ok
        print(f"{name:<18}{rid:>4}  {EXPECTED_CODE[name]:<18}{','.join(found) or '-':<30}{'yes' if ok else 'NO'}")
    clean_flagged = [r for r in range(len(CLEAN_QA)) if report[r]]
    print(f"\ncaught {caught}/{len(planted)} planted defects; clean rows flagged (false positives): {len(clean_flagged)} of {len(CLEAN_QA)}"
          + (f"  {[(r, report[r]) for r in clean_flagged]}" if clean_flagged else ""))
    print("Rows with no problem codes are the ones you would train on; the rest go to a human or are dropped.")


# ---------------------------------------------------------------------------
# PART 2 — loss masking, truncation, and the stop token
# ---------------------------------------------------------------------------
IGN = -100  # label value meaning 'no loss here' (the convention used by PyTorch cross-entropy and Hugging Face)
TOK = re.compile(r"<\|[a-z_]+\|>|\n|[A-Za-z0-9']+|[^\sA-Za-z0-9]")


def tokenize(s):
    return TOK.findall(s)


def build_example(msgs, mask=True, eos=True):
    """Tokens and labels. Trained tokens: assistant content + <|im_end|>. Role headers and other turns are prompt."""
    toks, labs = [], []
    for m in msgs:
        head, body, tail = tokenize(f"<|im_start|>{m['role']}\n"), tokenize(m["content"]), ["<|im_end|>", "\n"]
        is_a = m["role"] == "assistant"
        toks += head + body + tail
        labs += [IGN] * len(head)
        labs += body if (is_a or not mask) else [IGN] * len(body)
        labs += [tail[0] if ((is_a and eos) or not mask) else IGN, IGN]
    return toks, labs


def rag_style(rng, words, n):
    """Long prompt (context + question), short answer: typical for RAG-flavoured SFT data."""
    out = []
    for _ in range(n):
        ctx = " ".join(rng.choice(words) for _ in range(rng.randint(150, 300)))
        q = " ".join(rng.choice(words) for _ in range(8))
        a = " ".join(rng.choice(words) for _ in range(rng.randint(8, 25))) + "."
        out.append([{"role": "system", "content": "Answer using only the context."},
                    {"role": "user", "content": f"Context: {ctx}. Question: {q}?"}, {"role": "assistant", "content": a}])
    return out


def chatty(rng, words, n):
    """Short prompt, long answer."""
    out = []
    for _ in range(n):
        q = " ".join(rng.choice(words) for _ in range(rng.randint(10, 25)))
        a = " ".join(rng.choice(words) for _ in range(rng.randint(120, 200))) + "."
        out.append([{"role": "user", "content": q + "?"}, {"role": "assistant", "content": a}])
    return out


def bigram_train(examples, mask, eos):
    cnt, vocab = defaultdict(Counter), set()
    for msgs in examples:
        toks, labs = build_example(msgs, mask=mask, eos=eos)
        vocab.update(toks)
        for i in range(1, len(toks)):
            if labs[i] != IGN:
                cnt[toks[i - 1]][labs[i]] += 1
    return cnt, sorted(vocab)


def bigram_generate(cnt, vocab, rng, max_len=30, k=0.01):
    """Sample after the assistant header (previous token '\\n'); stop at <|im_end|> or max_len."""
    prev, out = "\n", []
    for _ in range(max_len):
        w = [cnt[prev][t] + k for t in vocab]
        t = rng.choices(vocab, weights=w)[0]
        if t == "<|im_end|>":
            return out, True
        out.append(t)
        prev = t
    return out, False


def part2():
    banner("PART 2 — Which tokens are trained, what truncation removes, and why the stop token must be in the loss")
    rng = random.Random(3)
    words = pseudo_words(11, 300)
    sets = {"RAG-style (long prompt, short answer)": rag_style(rng, words, 200), "chatty (short prompt, long answer)": chatty(rng, words, 200)}
    print("Share of tokens that carry loss, per example (mean of 200 examples):\n")
    print(f"{'dataset':<40}{'tokens/ex':>10}{'reply tokens':>14}{'loss on all tokens':>20}{'loss on reply only':>20}")
    for name, exs in sets.items():
        tot = rep = 0
        for msgs in exs:
            t, l = build_example(msgs)
            tot += len(t)
            rep += sum(1 for x in l if x != IGN)
        print(f"{name:<40}{tot / len(exs):>10.0f}{rep / len(exs):>14.1f}{'100% (reply ' + format(rep / tot, '.0%') + ')':>20}{'100% reply':>20}")
    print("\n'loss on all tokens' = the share of the training signal that is about the reply. With long prompts it is small: most of")
    print("the gradient would teach the model to predict context and questions it will never have to generate. Masking removes that.")

    exs = sets["RAG-style (long prompt, short answer)"]
    print("\nTruncation of the RAG-style set (200 examples) to a maximum length:\n")
    print(f"{'max_len':>8}{'too long':>10}{'cut-right: reply partly cut':>29}{'reply gone':>12}{'no stop token':>15}{'cut-context: reply intact':>27}")
    lens = []
    for msgs in exs:
        t, l = build_example(msgs)
        first = next(i for i, x in enumerate(l) if x != IGN)
        lens.append((len(t), first, len(t) - first))
    for ml in (200, 260, 340):
        over = [x for x in lens if x[0] > ml]
        gone = [x for x in over if x[1] >= ml]
        intact = sum(1 for x in lens if x[2] <= ml - 1)
        print(f"{ml:>8}{len(over):>10}{len(over) - len(gone):>29}{len(gone):>12}{len(over):>15}{intact:>27}")
    print("\n'cut-right' keeps the first max_len tokens: every over-long example loses its stop token, and some lose the whole reply, so")
    print("the example teaches nothing (or teaches 'answers have no end'). Safer: shorten the CONTEXT, drop the example, or raise max_len.")

    print("\nStop-token demo: a bigram model (stand-in for a language model) trained on the 16 support replies, 300 samples each:\n")
    data = [qa(q, a, "You are a concise support assistant.") for q, a in CLEAN_QA]
    prompt_side = set()
    for msgs in data:
        for m in msgs:
            if m["role"] != "assistant":
                prompt_side.add(tokenize(m["content"])[0])
    prompt_side.add("<|im_start|>")
    print(f"{'training setup':<42}{'stopped within 30 tokens':>26}{'mean length':>13}{'first token from prompt side':>30}")
    for label, mask, eos in (("reply-only loss, stop token in loss", True, True), ("reply-only loss, NO stop token in loss", True, False),
                             ("loss on all tokens, stop token in loss", False, True)):
        cnt, vocab = bigram_train(data, mask, eos)
        r = random.Random(5)
        stopped = length = bad = 0
        for _ in range(300):
            out, ok = bigram_generate(cnt, vocab, r)
            stopped += ok
            length += len(out)
            bad += bool(out) and out[0] in prompt_side
        print(f"{label:<42}{stopped / 300:>26.0%}{length / 300:>13.1f}{bad / 300:>30.0%}")
    print("\nWithout the stop token in the loss the model almost never stops (it runs to the length limit; the few stops are smoothing noise). Even")
    print("with it, this crude bigram sometimes wanders past 30 tokens. With loss on all tokens")
    print("it also learns to START replies like prompts. A bigram sees only the previous token, so the effect is exaggerated here; a")
    print("transformer conditions on the whole prefix, but the incentive is the same: whatever is in the loss is what gets learned.")


# ---------------------------------------------------------------------------
# PART 3 — hyper-parameters on a toy fine-tuning problem
# ---------------------------------------------------------------------------
CLASSES = ["summarize", "translate", "extract", "classify", "explain"]
K = len(CLASSES)
PRIMARY = {"summarize": ["summarize", "summary", "tldr"], "translate": ["translate", "translation", "into french"],
           "extract": ["extract", "pull out", "list all"], "classify": ["classify", "categorize", "label"],
           "explain": ["explain", "why does", "describe"]}
SECONDARY = {"summarize": ["shorten", "in brief", "key points"], "translate": ["how do you say", "in german", "say this in"],
             "extract": ["which names", "what dates", "who is mentioned"], "classify": ["which bucket", "is this positive", "sort this into"],
             "explain": ["walk me through", "help me understand", "break down"]}
FILLER = pseudo_words(21, 40)


def make_split(rng, n, noise=0.0):
    """n (text, label, slice). 'keyword' items contain a primary phrase, 'paraphrase' items a secondary one; fillers are noise.
    With probability `noise` the TRAINING label is replaced by a random other class (annotator mistakes)."""
    out = []
    for _ in range(n):
        c = rng.choice(CLASSES)
        sl = "keyword" if rng.random() < 0.6 else "paraphrase"
        phrase = rng.choice((PRIMARY if sl == "keyword" else SECONDARY)[c]).split()
        fill = [rng.choice(FILLER) for _ in range(rng.randint(5, 9))]
        pos = rng.randint(0, len(fill))
        text = " ".join(fill[:pos] + phrase + fill[pos:])
        lab = rng.choice([x for x in CLASSES if x != c]) if rng.random() < noise else c
        out.append((text, lab, sl))
    return out


def feats(text):
    w = text.split()
    return sorted(set(w) | {a + "_" + b for a, b in zip(w, w[1:])} | {"<bias>"})


def prep(rows):
    return [(feats(t), CLASSES.index(c)) for t, c, _ in rows]


def softmax(s):
    m = max(s)
    e = [math.exp(x - m) for x in s]
    z = sum(e)
    return [x / z for x in e]


def scores(W, fs):
    return [sum(W[k].get(f, 0.0) for f in fs) for k in range(K)]


def evaluate(W, data):
    loss = ok = 0
    for fs, y in data:
        p = softmax(scores(W, fs))
        loss -= math.log(max(p[y], 1e-12))
        ok += max(range(K), key=lambda k: p[k]) == y
    return loss / len(data), ok / len(data)


def train(tr, va, lr, epochs, batch=8, seed=0, snap=()):
    """Mini-batch SGD on softmax regression (stand-in for fine-tuning). Returns history [(epoch, train loss, val loss, val acc)]."""
    rng = random.Random(seed)
    W = [defaultdict(float) for _ in range(K)]
    idx = list(range(len(tr)))
    hist, snaps = [], {}
    for ep in range(1, epochs + 1):
        rng.shuffle(idx)
        for s in range(0, len(idx), batch):
            b = idx[s:s + batch]
            G = defaultdict(float)
            for i in b:
                fs, y = tr[i]
                p = softmax(scores(W, fs))
                for k in range(K):
                    g = (p[k] - (k == y)) / len(b)
                    for f in fs:
                        G[(k, f)] += g
            for (k, f), g in G.items():
                W[k][f] -= lr * g
        tl, _ = evaluate(W, tr)
        vl, vacc = evaluate(W, va)
        hist.append((ep, tl, vl, vacc))
        if ep in snap:
            snaps[ep] = [dict(w) for w in W]
    return hist, snaps


def mlp_eval(P, data):
    W1, b1, W2, b2 = P
    H = len(b1)
    loss = ok = 0
    for fs, y in data:
        pre = b1[:]
        for f in fs:
            v = W1.get(f)  # features never seen in training contribute nothing
            if v is not None:
                for j in range(H):
                    pre[j] += v[j]
        h = [math.tanh(x) for x in pre]
        p = softmax([b2[k] + sum(W2[k][j] * h[j] for j in range(H)) for k in range(K)])
        loss -= math.log(max(p[y], 1e-12))
        ok += max(range(K), key=lambda k: p[k]) == y
    return loss / len(data), ok / len(data)


def mlp_train(tr, va, lr, epochs, H=16, batch=8, seed=0):
    """Same task, more capacity: one tanh hidden layer (16 units) trained by mini-batch SGD with hand-written back-propagation.
    Returns [(epoch, train loss, train acc, val loss, val acc)]."""
    rng = random.Random(seed)
    W1, b1 = {}, [0.0] * H
    W2, b2 = [[rng.gauss(0, 0.3) for _ in range(H)] for _ in range(K)], [0.0] * K
    for fs, _ in tr:
        for f in fs:
            if f not in W1:
                W1[f] = [rng.gauss(0, 0.3) for _ in range(H)]
    idx, hist = list(range(len(tr))), []
    for ep in range(1, epochs + 1):
        rng.shuffle(idx)
        for s0 in range(0, len(idx), batch):
            b = idx[s0:s0 + batch]
            gW1, gb1, gW2, gb2 = {}, [0.0] * H, [[0.0] * H for _ in range(K)], [0.0] * K
            for i in b:
                fs, y = tr[i]
                pre = b1[:]
                for f in fs:
                    for j in range(H):
                        pre[j] += W1[f][j]
                h = [math.tanh(x) for x in pre]
                p = softmax([b2[k] + sum(W2[k][j] * h[j] for j in range(H)) for k in range(K)])
                dz = [(p[k] - (k == y)) / len(b) for k in range(K)]
                dp = [sum(dz[k] * W2[k][j] for k in range(K)) * (1 - h[j] * h[j]) for j in range(H)]
                for k in range(K):
                    gb2[k] += dz[k]
                    for j in range(H):
                        gW2[k][j] += dz[k] * h[j]
                for j in range(H):
                    gb1[j] += dp[j]
                for f in fs:
                    g = gW1.setdefault(f, [0.0] * H)
                    for j in range(H):
                        g[j] += dp[j]
            for k in range(K):
                b2[k] -= lr * gb2[k]
                for j in range(H):
                    W2[k][j] -= lr * gW2[k][j]
            for j in range(H):
                b1[j] -= lr * gb1[j]
            for f, g in gW1.items():
                for j in range(H):
                    W1[f][j] -= lr * g[j]
        P = (W1, b1, W2, b2)
        hist.append((ep,) + mlp_eval(P, tr) + mlp_eval(P, va))
    return hist


def mean(xs):
    xs = list(xs)
    return sum(xs) / len(xs)


def rule_predict(text):
    """The 'best prompt' stand-in: hand-written keyword rules (primary phrases only), default 'explain'."""
    for c in CLASSES:
        for p in PRIMARY[c]:
            if re.search(r"\b" + re.escape(p) + r"\b", text):
                return c
    return "explain"


def part3():
    banner("PART 3 — Learning rate, epochs, data size, label noise and early stopping (toy: softmax regression on bag-of-words)")
    print("Task: map an instruction ('... summarize ...' / '... walk me through ...') to one of 5 reply types. 60% of items contain a keyword,")
    print("40% a paraphrase; 5-9 filler words drawn from a pool of 40 give the model spurious patterns to latch onto. Validation and test")
    print("labels are clean; training labels are wrong at the stated noise rate. Means over 4 random datasets.\n")
    seeds = range(4)
    NOISE, N0, LR0 = 0.2, 100, 1.0

    def data(seed, n, noise):
        return prep(make_split(random.Random(1000 + seed), n, noise)), prep(make_split(random.Random(2000 + seed), 200))

    print(f"3a  Learning rate (n={N0}, {NOISE:.0%} label noise, 40 epochs, batch 8). Initial loss = ln 5 = 1.609.\n")
    print(f"{'lr':>8}{'train loss':>12}{'val loss':>10}{'val acc':>9}{'best val loss':>15}{'at epoch':>10}")
    for lr in (0.003, 0.03, 0.3, 1, 3, 30):
        rs = []
        for s in seeds:
            tr, va = data(s, N0, NOISE)
            h, _ = train(tr, va, lr, 40, seed=s)
            best = min(h, key=lambda x: x[2])
            rs.append((h[-1][1], h[-1][2], h[-1][3], best[2], best[0]))
        print(f"{lr:>8}" + "".join(f"{mean(r[i] for r in rs):>{w}.{d}f}" for i, (w, d) in enumerate([(12, 3), (10, 3), (9, 2), (15, 3), (10, 1)])))
    print("\nRead it row by row: a tiny rate has barely moved after 40 epochs (loss near 1.6); rates in the middle fit the training set and")
    print("land at similar validation loss; a huge rate overshoots (large, erratic validation loss). 'best val loss' is what early stopping")
    print("would have kept; when it equals the last-epoch value, there was nothing to stop early for.")

    print(f"\n3b  Epochs: training loss vs. validation loss (n={N0}, {NOISE:.0%} label noise). Left: the linear model (lr={LR0}). Right: a small")
    print("    neural net with the same inputs (16 hidden units, lr=0.3), i.e. more capacity to memorise.\n")
    lin = [train(*data(s, N0, NOISE), LR0, 40, seed=s)[0] for s in seeds]
    net = [mlp_train(*data(s, N0, NOISE), 0.3, 40, seed=s) for s in seeds]
    print(f"{'epoch':>6} |{'lin train':>10}{'lin val':>9}{'lin acc':>9} |{'net train':>10}{'net val':>9}{'net acc':>9}")
    for e in (1, 2, 3, 5, 8, 12, 20, 30, 40):
        print(f"{e:>6} |{mean(c[e - 1][1] for c in lin):>10.3f}{mean(c[e - 1][2] for c in lin):>9.3f}{mean(c[e - 1][3] for c in lin):>9.2f} |"
              f"{mean(c[e - 1][1] for c in net):>10.3f}{mean(c[e - 1][3] for c in net):>9.3f}{mean(c[e - 1][4] for c in net):>9.2f}")
    lv = [mean(c[e][2] for c in lin) for e in range(40)]
    nv = [mean(c[e][3] for c in net) for e in range(40)]
    lb, nb = min(range(40), key=lambda e: lv[e]), min(range(40), key=lambda e: nv[e])
    print(f"\nlinear: lowest mean validation loss {lv[lb]:.3f} at epoch {lb + 1}; at epoch 40 {lv[39]:.3f}.   "
          f"net: lowest {nv[nb]:.3f} at epoch {nb + 1}; at epoch 40 {nv[39]:.3f}, while its training loss kept falling to {mean(c[39][1] for c in net):.3f}.")
    print("Training loss alone says 'keep going' for both (the network is less accurate overall: capacity plus noisy labels; read the SHAPE).")
    print("Whether validation loss turns UP depends on capacity vs. data: the linear model is")
    print("barely hurt, the network memorises the noisy labels and drifts. LLMs have far more capacity than this network, which is why SFT")
    print("recipes use few epochs (commonly 1-3, a convention to verify, not a rule) and pick the checkpoint on a validation set.")

    print(f"\n3c  Data size and label noise: validation accuracy at the early-stopping epoch vs. after 40 epochs (lr={LR0})\n")
    print(f"{'n':>5} | {'clean: early stop':>18}{'clean: epoch 40':>17} | {'20% noise: early stop':>22}{'20% noise: epoch 40':>21}")
    for n in (25, 50, 100, 200):
        cells = []
        for noise in (0.0, NOISE):
            es, last = [], []
            for s in seeds:
                tr, va = data(s, n, noise)
                h, _ = train(tr, va, LR0, 40, seed=s)
                es.append(min(h, key=lambda x: x[2])[3])
                last.append(h[-1][3])
            cells += [mean(es), mean(last)]
        print(f"{n:>5} | {cells[0]:>18.2f}{cells[1]:>17.2f} | {cells[2]:>22.2f}{cells[3]:>21.2f}")
    print("\nThis is a learning curve: if accuracy is still climbing at your largest n, more data helps; if it flattens, the ceiling is elsewhere.")
    print("Noisy labels cost accuracy at every n. Identical 'early stop' and 'epoch 40' columns mean this linear model is not hurt by training on;")
    print("3b shows the network, where it is.")

    print("\n3d  A fair evaluation on a held-out TEST set (600 clean items) against a non-tuned baseline, at two training-set sizes (lr=1.0, 20% noise)\n")
    te_rows = make_split(random.Random(9), 600)
    te = prep(te_rows)
    gold = [CLASSES.index(c) for _, c, _ in te_rows]
    sl = [s for _, _, s in te_rows]
    rules = [CLASSES.index(rule_predict(t)) for t, _, _ in te_rows]

    def pred(W):
        return [max(range(K), key=lambda k: scores(W, fs)[k]) for fs, _ in te]

    print(f"{'system':<36}{'overall':>9}{'95% CI':>16}{'keyword slice':>15}{'paraphrase slice':>18}")
    results = {}
    for n in (100, 1000):
        tr = prep(make_split(random.Random(7), n, NOISE))
        va = prep(make_split(random.Random(8), 200))
        h, _ = train(tr, va, LR0, 40, seed=7)
        best = min(h, key=lambda x: x[2])[0]
        _, snaps = train(tr, va, LR0, 40, seed=7, snap=(best, 40))
        results[n] = {f"tuned n={n}, early stop (epoch {best})": pred(snaps[best]), f"tuned n={n}, 40 epochs": pred(snaps[40])}
    systems = {"keyword rules (no training)": rules}
    for n in results:
        systems.update(results[n])
    hit = {name: [int(p == g) for p, g in zip(ps, gold)] for name, ps in systems.items()}
    for name, h_ in hit.items():
        k = sum(h_)
        lo, hi = wilson(k, len(h_))
        kw = [x for x, s_ in zip(h_, sl) if s_ == "keyword"]
        pp = [x for x, s_ in zip(h_, sl) if s_ == "paraphrase"]
        print(f"{name:<36}{k / len(h_):>9.3f}{f'[{lo:.2f}, {hi:.2f}]':>16}{sum(kw) / len(kw):>15.2f}{sum(pp) / len(pp):>18.2f}")
    names = list(hit)
    print()
    for b in (names[1], names[3]):
        lo, hi = paired_bootstrap(hit[names[0]], hit[b])
        print(f"paired difference  {b} - rules: {mean(hit[b]) - mean(hit[names[0]]):+.3f}  95% bootstrap [{lo:+.3f}, {hi:+.3f}]  sign test p = {sign_test_p(hit[names[0]], hit[b]):.3g}")
    print("\nCompare with the BEST non-tuned system you have (rules stand in for a well-engineered prompt), overall AND by slice: a tuned model")
    print("can lose on the slice the baseline already handles while winning on the one it cannot. One seed per row: 3a-3c show the spread.")
    print("Real LLM learning rates are tiny by comparison (orientation only, check your framework's docs: ~1e-5 to 5e-5 for full fine-tuning,")
    print("~1e-4 to 3e-4 for LoRA adapters, Day 3). Never copy the toy values; sweep your own, with a validation set.")


# ---------------------------------------------------------------------------
# PART 4 — domain adaptation: fragmentation and forgetting (toy)
# ---------------------------------------------------------------------------
GENERAL = ("the and of to in is you that it he was for on are with as his they be at one have this from or had by hot word but what some we "
           "can out other were all there when up use your how said an each she which do their time if will way about many then them write would "
           "like so these her long make thing see him two has look more day could go come did number sound no most people my over know water "
           "than call first who may down side been now find any new work part take get place made live where after back little only round man "
           "year came show every good give our under name very through just form sentence great think say help low line differ turn cause much "
           "mean before move right boy old too same tell does set three want air well also play small end put home read hand port large spell "
           "add even land here must big high such follow act why ask men change went light kind off need house picture try us again animal point "
           "mother world near build self earth father").split()
HELD_OUT_GENERAL = ["window", "garden", "moment", "family", "morning", "table", "river", "button"]
DOMAIN = ["subrogation", "indemnification", "coinsurance", "deductible", "adjudication", "reinsurance", "underwriting",
          "actuarial", "premiums", "claimant", "exclusions", "endorsement"]


def train_bpe(word_freq, n_merges):
    vocab = {tuple(w) + ("</w>",): f for w, f in word_freq.items()}
    merges = []
    for _ in range(n_merges):
        pairs = Counter()
        for sym, f in vocab.items():
            for a, b in zip(sym, sym[1:]):
                pairs[(a, b)] += f
        if not pairs:
            break
        best = max(pairs, key=lambda p: (pairs[p], p))
        merges.append(best)
        new = {}
        for sym, f in vocab.items():
            out, i = [], 0
            while i < len(sym):
                if i < len(sym) - 1 and (sym[i], sym[i + 1]) == best:
                    out.append(sym[i] + sym[i + 1])
                    i += 2
                else:
                    out.append(sym[i])
                    i += 1
            new[tuple(out)] = new.get(tuple(out), 0) + f
        vocab = new
    return merges


def bpe_encode(word, merges):
    sym = list(word) + ["</w>"]
    for a, b in merges:
        out, i = [], 0
        while i < len(sym):
            if i < len(sym) - 1 and sym[i] == a and sym[i + 1] == b:
                out.append(a + b)
                i += 2
            else:
                out.append(sym[i])
                i += 1
        sym = out
    return [s for s in sym if s != "</w>"] or ["</w>"]


G_DET, G_PREP = ["the", "a", "this", "that"], ["in", "on", "near", "with", "for"]
G_ADJ = ["old", "small", "bright", "quiet", "heavy", "green", "cold", "narrow"]
G_NOUN = ["house", "river", "garden", "teacher", "window", "road", "bird", "table", "child", "market", "tree", "boat"]
G_VERB = ["sees", "builds", "crosses", "follows", "holds", "finds", "leaves", "reads"]
D_ADJ = ["covered", "excluded", "disputed", "pending", "approved"]
D_NOUN = ["claim", "policy", "premium", "deductible", "insurer", "adjuster", "coverage", "liability"]
D_VERB = ["denies", "approves", "reviews", "covers", "settles", "disputes"]


def gen_general(r):
    return ["<s>", r.choice(G_DET), r.choice(G_ADJ), r.choice(G_NOUN), r.choice(G_VERB), r.choice(G_PREP), r.choice(G_DET), r.choice(G_NOUN), "."]


def gen_domain(r):
    return ["<s>", r.choice(G_DET), r.choice(D_ADJ), r.choice(D_NOUN), r.choice(D_VERB), r.choice(G_DET), r.choice(D_NOUN),
            r.choice(G_PREP), r.choice(G_DET), r.choice(D_NOUN), "."]


def bigram_counts(sents):
    c = defaultdict(Counter)
    for s in sents:
        for a, b in zip(s, s[1:]):
            c[a][b] += 1
    return c


def perplexity(counts, vocab_size, sents, k=0.05):
    ll = n = 0
    for s in sents:
        for a, b in zip(s, s[1:]):
            tot = sum(counts[a].values()) if a in counts else 0
            ll += math.log((counts[a][b] + k) / (tot + k * vocab_size)) if a in counts else math.log(1 / vocab_size)
            n += 1
    return math.exp(-ll / n)


def part4():
    banner("PART 4 — Domain adaptation: domain terms fragment into many tokens; domain loss falls, general loss can rise (toy)")
    print(f"4a  Fragmentation. A toy BPE tokenizer (120 merges) trained on {len(set(GENERAL))} common words, then on the same words + {len(DOMAIN)} domain words.\n")
    base = Counter({w: int(1000 / (i + 1)) + 1 for i, w in enumerate(GENERAL)})
    m_gen = train_bpe(base, 120)
    both = Counter(base)
    for w in DOMAIN:
        both[w] += 30
    m_both = train_bpe(both, 120)
    print(f"{'word':<18}{'general-only tokenizer':<40}{'tokenizer that has seen the domain'}")
    for w in ("subrogation", "indemnification", "deductible", "window", "morning"):
        show = lambda m: " ".join(bpe_encode(w, m)).replace("</w>", "")  # '</w>' marks 'end of word' inside the last piece
        print(f"{w:<18}{show(m_gen):<40}{show(m_both)}")
    for label, words in (("held-out general words", HELD_OUT_GENERAL), ("domain terms", DOMAIN)):
        a = mean(len(bpe_encode(w, m_gen)) for w in words)
        b = mean(len(bpe_encode(w, m_both)) for w in words)
        print(f"mean tokens per word, {label:<24} general-only {a:.2f}   with domain {b:.2f}")
    print("Rare domain terms cost more tokens (measured above): more cost, context use and latency per word. Whether pieces are harder to learn")
    print("from is not measured here. Real tokenizers are fixed at pretraining: in practice you accept the fragmentation, or (rarely) extend")
    print("the vocabulary and continue pretraining. Measure yours on your own terms (stretch exercise).")

    print("\n4b  Forgetting and replay (count-based bigram model: 'fine-tuning' = adding domain counts with weight w; replay = mixing general text in).\n")
    r = random.Random(4)
    pre = [gen_general(r) for _ in range(4000)]
    dom = [gen_domain(r) for _ in range(300)]
    test_g = [gen_general(random.Random(100 + i)) for i in range(400)]
    test_d = [gen_domain(random.Random(900 + i)) for i in range(400)]
    vocab = {t for s in pre + dom + test_g + test_d for t in s}
    V = len(vocab)
    Gc = bigram_counts(pre)
    Dc = bigram_counts(dom)

    def mixed(w, replay_sents):
        c = defaultdict(Counter)
        for a, row in Gc.items():
            for b, n in row.items():
                c[a][b] += n
        extra = bigram_counts(replay_sents) if replay_sents else {}
        for src in (Dc, extra):
            for a, row in src.items():
                for b, n in row.items():
                    c[a][b] += w * n
        return c

    print(f"{'domain weight w':>16}{'replay sentences':>18}{'domain perplexity':>20}{'general perplexity':>20}")
    rr = random.Random(77)
    configs = [(0, 0), (1, 0), (3, 0), (10, 0), (30, 0), (100, 0), (30, 100), (30, 300), (30, 1000), (100, 1000)]
    for w, m in configs:
        rep = [gen_general(rr) for _ in range(m)]
        c = mixed(w, rep)
        print(f"{w:>16}{m:>18}{perplexity(c, V, test_d):>20.2f}{perplexity(c, V, test_g):>20.2f}")
    print("\nMore weight on domain data lowers domain perplexity and, once it dominates the shared contexts (the, a, in, on ...), raises general")
    print("perplexity. Replay moves you along the trade-off: more general text, less forgetting, less domain gain. In a neural model the")
    print("mechanism differs (shared weights are overwritten); the trade-off and the remedies (replay data, lower learning rate, fewer epochs, LoRA) are the same.")
    print("The 300 domain sentences here are SFT-sized. Continued pretraining would use a large raw domain corpus (millions to billions of")
    print("tokens) and far more compute; it changes the same weights, so the same trade-off, replay and learning-rate care apply.")


# ---------------------------------------------------------------------------
# PART 5 — real model: a wrong template
# ---------------------------------------------------------------------------
QUESTIONS = [("What is the capital of France?", "paris"), ("How many days are in a week?", "seven|7"),
             ("What color do you get by mixing blue and yellow?", "green"), ("Who wrote the play Romeo and Juliet?", "shakespeare"),
             ("What is the chemical symbol for water?", "h2o|h₂o"), ("What is the largest planet in our solar system?", "jupiter"),
             ("How many continents are there?", "seven|7"), ("What gas do plants absorb from the air?", "carbon dioxide|co2|co₂")]
EMBED_HINTS = ("embed", "bge", "minilm", "e5", "gte", "arctic")
LEAK_MARKERS = ("<|im_", "[inst]", "[/inst]", "\nquestion:", "\nuser", "\nhuman:", "### instruction", "<start_of_turn>", "<|start_header_id|>")


def http_json(path, payload=None, timeout=300):
    data = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(OLLAMA_URL + path, data, {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def part5(model):
    banner(f"PART 5 — A real model ('{model}'): the same question with the right template, no template, and a wrong template")
    instr = " Answer in one short sentence."
    tmpl = ""
    try:
        tmpl = http_json("/api/show", {"model": model, "name": model}, timeout=30).get("template", "") or ""
    except (urllib.error.URLError, TimeoutError, OSError, ValueError):
        pass
    print(f"The model's own template (from /api/show), first 300 chars:\n  {tmpl[:300]!r}\n" if tmpl else "(could not read the model's template)\n")
    wrong_kind = "chatml" if ("[INST]" in tmpl or "<|im_start|>" not in tmpl) else "inst"
    print(f"'Wrong template' used below: {wrong_kind} (chosen to differ from this model's template).")
    conds = {
        "A right template (/api/chat)": lambda q: ("/api/chat", {"model": model, "stream": False, "messages": [{"role": "user", "content": q + instr}],
                                                                "options": {"temperature": 0, "num_predict": 80}}),
        "B no template (raw 'Q: .. A:')": lambda q: ("/api/generate", {"model": model, "stream": False, "raw": True, "prompt": f"Question: {q}{instr}\nAnswer:",
                                                                      "options": {"temperature": 0, "num_predict": 80}}),
        f"C wrong template ({wrong_kind}, raw)": lambda q: ("/api/generate", {"model": model, "stream": False, "raw": True,
                                                                              "prompt": (render_chatml if wrong_kind == "chatml" else render_inst)(
                                                                                  [{"role": "user", "content": q + instr}], gen=True),
                                                                              "options": {"temperature": 0, "num_predict": 80}}),
    }
    print(f"\n{len(QUESTIONS)} questions, temperature 0, at most 80 new tokens each. 'stopped' = the model ended its own turn (done_reason 'stop').\n")
    print(f"{'condition':<34}{'correct':>9}{'stopped':>9}{'mean tokens':>13}{'control-token / next-turn leak':>32}")
    samples = {}
    for name, build in conds.items():
        ok = stop = leak = toks = 0
        for q, pat in QUESTIONS:
            path, payload = build(q)
            r = http_json(path, payload)
            text = (r.get("message", {}).get("content") if path == "/api/chat" else r.get("response")) or ""
            ok += bool(re.search(pat, text.lower()))
            stop += r.get("done_reason") == "stop"
            toks += int(r.get("eval_count", 0) or 0)
            leak += any(m in text.lower() for m in LEAK_MARKERS)
            samples.setdefault(name, text.strip().replace("\n", " ")[:160])
        n = len(QUESTIONS)
        print(f"{name:<34}{ok / n:>9.2f}{stop / n:>9.2f}{toks / n:>13.1f}{leak / n:>32.2f}")
    print("\nFirst answer under each condition:")
    for name, s in samples.items():
        print(f"  {name:<34}{s!r}")
    print("\nQuestions to answer from YOUR numbers: which condition stops by itself? which leaks template tokens or invents the next turn?")
    print("What does this predict for a model fine-tuned with one template and served with another?")


def main():
    ap = argparse.ArgumentParser(description="SFT lab")
    ap.add_argument("--no-llm", action="store_true", help="skip Part 5 (Ollama)")
    ap.add_argument("--gen-model", help="Ollama chat model for Part 5")
    args = ap.parse_args()
    part1()
    part2()
    part3()
    part4()
    if args.no_llm:
        return
    try:
        models = http_json("/api/tags", timeout=5).get("models", [])
    except (urllib.error.URLError, TimeoutError, OSError):
        print("\n[!] Ollama not reachable — skipping Part 5.")
        return
    chat = sorted((m for m in models if m.get("size", 0) < 20e9 and not any(h in m["name"].lower() for h in EMBED_HINTS)),
                  key=lambda m: m.get("size", 0))
    model = args.gen_model or (chat[0]["name"] if chat else None)
    if not model:
        print("\n[!] No chat model installed — `ollama pull qwen2.5:7b`, then re-run Part 5.")
        return
    try:
        part5(model)
    except (urllib.error.URLError, TimeoutError, OSError) as e:
        print(f"\n[!] Part 5 failed: {e}")


if __name__ == "__main__":
    main()
