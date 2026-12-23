#!/usr/bin/env python3
"""
Lab W2-D3: Reasoning Prompts — Chain of Thought, Self-Consistency, ReAct,
           Tree of Thoughts and Self-Reflection
==========================================================================

OBJECTIVE
---------
Implement the control logic behind the main reasoning patterns, first OFFLINE
(so the mechanics are visible and deterministic), then against a real model.

  Part 1  ReAct engine (Thought -> Action -> Observation loop) driven by a
          SCRIPTED model, with real tools, error handling, and a step limit.
  Part 2  Tree of Thoughts in miniature (Game of 24): branch, evaluate, prune,
          and why the quality of the evaluator matters.
  Part 3  Self-consistency simulated: why majority voting over diverse
          reasoning paths beats a single sample.
  Part 4  (Ollama) Direct answer vs Chain-of-Thought vs Self-consistency on 8
          word problems.
  Part 5  (Ollama) ReAct with a real model and tools.
  Part 6  (Ollama) Self-reflection: draft -> critique -> revise.

WHAT YOU SHOULD LEARN
---------------------
* CoT = give the model room to write intermediate steps before the answer.
  It helps on multi-step problems and costs extra output tokens.
* Self-consistency = sample several CoT answers (temperature > 0), majority vote.
* ReAct = interleave reasoning with ACTIONS (tool calls); the app executes the
  tool and feeds back an OBSERVATION. This loop is the heart of agents.
* ToT = explore several candidate "thoughts", score them, keep the promising
  ones, backtrack. More powerful, much more expensive.
* Reflection = model critiques and revises its own draft; works best with
  concrete criteria or external checks, not vague "make it better".

TECHNOLOGIES
------------
Python 3.9+ standard library only. Ollama optional (Parts 4-6).

USAGE
-----
    python3 reasoning_prompts_lab.py --no-llm
    python3 reasoning_prompts_lab.py                # all parts
    python3 reasoning_prompts_lab.py --models qwen2.5:7b --sc 3   # fewer samples = faster
    python3 reasoning_prompts_lab.py --sc 0         # skip self-consistency
"""

import argparse
import ast
import json
import operator
import random
import re
import urllib.error
import urllib.request
from collections import Counter
from fractions import Fraction
from itertools import combinations

OLLAMA_URL = "http://localhost:11434"

# ---------------------------------------------------------------------------
# Tools for ReAct (real, deterministic)
# ---------------------------------------------------------------------------
_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
        ast.Div: operator.truediv, ast.Pow: operator.pow, ast.USub: operator.neg,
        ast.Mod: operator.mod}


def calculator(expr):
    """Safely evaluate arithmetic. NEVER use eval() on model output: it is untrusted input."""
    def ev(node):
        if isinstance(node, ast.Expression):
            return ev(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
            return _OPS[type(node.op)](ev(node.left), ev(node.right))
        if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
            return _OPS[type(node.op)](ev(node.operand))
        raise ValueError("unsupported expression")
    return ev(ast.parse(expr.strip(), mode="eval"))


KB = {"iceland population": "about 380000 people (2023)",
      "france population": "about 68000000 people (2023)"}


def lookup(query):
    q = query.strip().lower()
    for key, val in KB.items():
        if key in q or q in key:
            return val
    return "no result"


TOOLS = {"calculator": calculator, "lookup": lookup}

REACT_HEADER = """Answer the question by interleaving Thought, Action and Observation steps.
Available tools:
- lookup[query]: look up a fact in a small knowledge base
- calculator[expression]: evaluate an arithmetic expression, e.g. calculator[380000*0.15]
Format (one step at a time):
Thought: your reasoning about what to do next
Action: tool_name[input]
You will then receive an Observation. Repeat. When you know the answer write:
Final Answer: <answer>

"""


def run_react(llm, question, tools, max_steps=6, verbose=True):
    """
    The ReAct loop. The MODEL only produces text; THIS CODE parses actions, runs tools,
    appends observations, and enforces limits (max_steps, unknown tools, bad format).
    """
    transcript = f"Question: {question}\n"
    for step in range(1, max_steps + 1):
        out = llm(REACT_HEADER + transcript).split("Observation:")[0].rstrip()
        transcript += out + "\n"
        if verbose:
            print(f"  [step {step}] " + out.replace("\n", "\n            "))
        final = re.search(r"Final Answer:\s*(.*)", out)
        if final:
            return final.group(1).strip(), step
        act = re.search(r"Action:\s*(\w+)\[(.*)\]", out)
        if not act:
            obs = "format error: reply with 'Action: tool[input]' or 'Final Answer: ...'"
        elif act.group(1) not in tools:
            obs = f"unknown tool '{act.group(1)}'. Available: {', '.join(tools)}"
        else:
            try:
                obs = str(tools[act.group(1)](act.group(2)))
            except Exception as e:  # tool errors become observations the model can recover from
                obs = f"error: {e}"
        transcript += f"Observation: {obs}\n"
        if verbose:
            print(f"            Observation: {obs}")
    return None, max_steps


def scripted_llm(steps):
    """A fake 'model' that replays canned outputs, so Part 1 is deterministic."""
    it = iter(steps)
    return lambda prompt: next(it)


def part1():
    print("=" * 76)
    print("PART 1 — ReAct loop with a scripted model (note the recovery from a bad tool call)")
    print("=" * 76)
    q = "What is 15% of the population of Iceland?"
    print(f"Question: {q}\n")
    llm = scripted_llm([
        "Thought: I need Iceland's population.\nAction: search[iceland population]",   # wrong tool
        "Thought: 'search' doesn't exist; use lookup.\nAction: lookup[iceland population]",
        "Thought: Population is 380000. Now 15% of that.\nAction: calculator[380000*0.15]",
        "Thought: I have the result.\nFinal Answer: 57000 people",
    ])
    ans, steps = run_react(llm, q, TOOLS)
    print(f"\n=> Final answer: {ans!r} in {steps} steps")
    print("The model never did the arithmetic or the lookup: the APPLICATION did, and the")
    print("results came back as Observations. That separation is what makes agents testable.")
    print(f"\nTool safety check: calculator('2**10') = {calculator('2**10')}; ", end="")
    try:
        calculator("__import__('os').system('echo hacked')")
    except Exception as e:
        print(f"malicious expression rejected ({e})")


# ---------------------------------------------------------------------------
# Part 2 — Tree of Thoughts in miniature: Game of 24
# ---------------------------------------------------------------------------
def expand(state):
    """A 'thought' = combine two numbers with one operation. state = tuple of (value, expr)."""
    for i, j in combinations(range(len(state)), 2):
        (a, ea), (b, eb) = state[i], state[j]
        rest = tuple(s for k, s in enumerate(state) if k not in (i, j))
        cands = [(a + b, f"({ea}+{eb})"), (a * b, f"({ea}*{eb})"),
                 (a - b, f"({ea}-{eb})"), (b - a, f"({eb}-{ea})")]
        if b != 0:
            cands.append((a / b, f"({ea}/{eb})"))
        if a != 0:
            cands.append((b / a, f"({eb}/{ea})"))
        for v, e in cands:
            yield rest + ((v, e),)


def solved(state):
    return len(state) == 1 and state[0][0] == 24


def exhaustive(state, counter):
    counter[0] += 1
    if solved(state):
        return state[0][1]
    if len(state) == 1:
        return None
    for nxt in expand(state):
        r = exhaustive(nxt, counter)
        if r:
            return r
    return None


def heuristic(state):
    """Cheap evaluator ('value' prompt in the paper): how close is any number to 24?"""
    return min(abs(24 - v) for v, _ in state) + 0.01 * len(state)


def reachable_min_dist(state):
    """Look-ahead: best possible distance to 24 reachable from this state (exact for small states)."""
    if len(state) == 1:
        return abs(24 - state[0][0])
    return min(reachable_min_dist(n) for n in expand(state))


def heuristic_strong(state):
    """A better evaluator: looks ahead (like the 'sure / maybe / impossible' value prompt in ToT)."""
    return reachable_min_dist(state) if len(state) <= 3 else heuristic(state)


def beam(state, width, score=heuristic):
    """Keep only the `width` most promising states per level (breadth-limited ToT)."""
    frontier, visited = [state], 0
    while frontier:
        nxt_level = []
        for s in frontier:
            for n in expand(s):
                visited += 1
                if solved(n):
                    return n[0][1], visited
                if len(n) > 1:
                    nxt_level.append(n)
        nxt_level.sort(key=score)
        frontier = nxt_level[:width]
    return None, visited


def part2():
    print("\n" + "=" * 76)
    print("PART 2 — Tree of Thoughts in miniature: make 24 from [4, 9, 10, 13]")
    print("=" * 76)
    start = tuple((Fraction(n), str(n)) for n in (4, 9, 10, 13))
    counter = [0]
    sol = exhaustive(start, counter)
    print(f"Exhaustive search : solution {sol}, explored {counter[0]:,} states")
    for label, score in (("WEAK evaluator   (closest-to-24)", heuristic),
                         ("STRONG evaluator (look-ahead)   ", heuristic_strong)):
        print(f"\n{label}")
        for w in (1, 3, 10, 100):
            sol, visited = beam(start, w, score)
            print(f"  beam width {w:<3}: {'solution ' + sol if sol else 'NO solution found':<28} "
                  f"states generated {visited:,}")
    print("\nToT = propose several thoughts, EVALUATE them, keep the best, backtrack. In the real")
    print("method the proposer and evaluator are LLM calls, so every state costs tokens.")
    print("The result depends on the EVALUATOR: a misleading one ('closeness to 24') prunes the")
    print("winning path even with a wide beam; a good one finds it with a tiny beam. Quality of")
    print("the value signal, not just breadth, drives cost vs. quality. Use ToT only for")
    print("problems that truly need search (planning, puzzles), not for routine Q&A.")


# ---------------------------------------------------------------------------
# Part 3 — Self-consistency, simulated
# ---------------------------------------------------------------------------
def part3():
    print("\n" + "=" * 76)
    print("PART 3 — Self-consistency (majority vote), simulated")
    print("=" * 76)
    rng = random.Random(0)
    p_correct = 0.6                              # each sampled reasoning path is right 60% of the time
    wrong_answers = list(range(1, 9))            # wrong paths scatter over many different answers
    trials = 4000

    def one_sample():
        return "RIGHT" if rng.random() < p_correct else rng.choice(wrong_answers)

    print(f"Each sample is correct with p={p_correct}; wrong samples scatter over 8 answers.\n")
    print(f"{'samples (n)':>12}{'majority-vote accuracy':>26}")
    for n in (1, 3, 5, 9, 15):
        wins = sum(Counter(one_sample() for _ in range(n)).most_common(1)[0][0] == "RIGHT"
                   for _ in range(trials))
        print(f"{n:>12}{wins / trials:>26.1%}")
    print("\nAccuracy rises because errors are DIVERSE while the right answer is consistent.")
    print("Caveats: cost grows linearly with n; it fails if the model is systematically wrong")
    print("(errors agree); it needs an answer you can compare (numbers, labels, short text).")


# ---------------------------------------------------------------------------
# Ollama helpers
# ---------------------------------------------------------------------------
def http_json(path, payload=None, timeout=600):
    data = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(
        OLLAMA_URL + path, data, {"Content-Type": "application/json"} if data else {})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def installed_models():
    try:
        return http_json("/api/tags", timeout=5).get("models", [])
    except (urllib.error.URLError, TimeoutError, OSError):
        return None


def pick_model(models, max_bytes=20e9):
    """Default: the largest installed chat model under 20 GB (reasoning needs capability)."""
    ok = [m for m in models if m.get("size", 0) < max_bytes
          and not any(h in m["name"].lower() for h in ("embed", "bge", "minilm"))]
    ok.sort(key=lambda m: m.get("size", 0))
    return ok[-1]["name"] if ok else None


def ask(model, prompt, temperature=0.0, num_predict=600, stop=None):
    opts = {"temperature": temperature, "num_predict": num_predict}
    if stop:
        opts["stop"] = stop
    r = http_json("/api/generate", {"model": model, "prompt": prompt,
                                    "stream": False, "options": opts})
    text = re.sub(r"<think>.*?</think>", "", r.get("response", ""), flags=re.S).strip()
    return text, r.get("eval_count", 0)


# ---------------------------------------------------------------------------
# Part 4 — Direct vs CoT vs Self-consistency
# ---------------------------------------------------------------------------
PROBLEMS = [
    ("A shop sells pens at 3 for $2. How much do 18 pens cost, in dollars?", 12),
    ("A train travels 60 km/h for 2.5 hours, then 80 km/h for 1.5 hours. How many km in total?", 270),
    ("Tom has 3 times as many marbles as Ann. Together they have 48. How many does Tom have?", 36),
    ("A recipe needs 250 g of flour for 4 people. How many grams for 10 people?", 625),
    ("A shirt costs $40 after a 20% discount. What was the original price in dollars?", 50),
    ("If 5 machines make 5 widgets in 5 minutes, how many minutes do 100 machines need for 100 widgets?", 5),
    ("A bat and a ball cost $1.10 in total. The bat costs $1.00 more than the ball. How many cents does the ball cost?", 5),
    ("A tank fills in 6 hours with pipe A alone and 3 hours with pipe B alone. With both open, how many hours?", 2),
]

DIRECT = "{q}\nAnswer with only the final number, nothing else."
COT = ("{q}\nThink step by step, showing your work briefly. "
       "Finish with a last line exactly of the form 'Answer: <number>'.")


def extract_number(text):
    m = re.search(r"Answer:\s*\$?\s*(-?[\d,]*\.?\d+)", text, re.I)
    if m:
        s = m.group(1)
    else:
        nums = re.findall(r"-?\d[\d,]*\.?\d*", text)
        if not nums:
            return None
        s = nums[-1]
    try:
        return float(s.replace(",", "").rstrip("."))
    except ValueError:
        return None


def is_right(pred, gold):
    return pred is not None and abs(pred - gold) < 1e-6


def part4(model, sc_n):
    print("\n" + "=" * 76)
    print(f"PART 4 — Direct vs Chain-of-Thought vs Self-consistency on '{model}'")
    print("=" * 76)
    ask(model, "Hi", num_predict=1)
    d_ok = c_ok = s_ok = 0
    d_tok = c_tok = 0
    for q, gold in PROBLEMS:
        dt, dn = ask(model, DIRECT.format(q=q), num_predict=30)
        ct, cn = ask(model, COT.format(q=q))
        d, c = extract_number(dt), extract_number(ct)
        d_ok += is_right(d, gold)
        c_ok += is_right(c, gold)
        d_tok += dn
        c_tok += cn
        line = f"  gold={gold:<5} direct={d!s:<7} cot={c!s:<7}"
        if sc_n:
            votes = [extract_number(ask(model, COT.format(q=q), temperature=0.8)[0])
                     for _ in range(sc_n)]
            votes = [v for v in votes if v is not None]
            maj = Counter(votes).most_common(1)[0][0] if votes else None
            s_ok += is_right(maj, gold)
            line += f" self-consistency({sc_n})={maj}"
        print(line)
    n = len(PROBLEMS)
    print(f"\n{'method':<28}{'accuracy':>9}{'avg output tokens':>20}")
    print(f"{'direct':<28}{d_ok:>6}/{n}{d_tok / n:>20.0f}")
    print(f"{'chain-of-thought':<28}{c_ok:>6}/{n}{c_tok / n:>20.0f}")
    if sc_n:
        print(f"{'self-consistency (n=' + str(sc_n) + ')':<28}{s_ok:>6}/{n}{c_tok / n * sc_n:>19.0f}~")
    print("\nCoT buys accuracy with output tokens (cost + latency). On easy problems or strong")
    print("reasoning models the gain can be zero; measure on YOUR tasks. Several of these are")
    print("classic traps (bat-and-ball, widgets): intuition answers fast and wrong.")


# ---------------------------------------------------------------------------
# Part 5 — ReAct with a real model
# ---------------------------------------------------------------------------
def part5(model):
    print("\n" + "=" * 76)
    print(f"PART 5 — Real ReAct loop with '{model}' (tools: lookup, calculator)")
    print("=" * 76)
    q = "What is 15% of the population of Iceland? Use the tools."
    print(f"Question: {q}\n")
    llm = lambda prompt: ask(model, prompt, num_predict=150, stop=["Observation:"])[0]
    ans, steps = run_react(llm, q, TOOLS, max_steps=6)
    print(f"\n=> {'Final answer: ' + repr(ans) if ans else 'No final answer within the step limit'}"
          f" ({steps} steps)  [expected ~57000]")
    print("Small models often break the format or hallucinate an Observation. That is why the")
    print("loop stops generation at 'Observation:' and the app, not the model, supplies it.")
    print("Production agents use native function calling (Week 6) instead of text parsing.")


# ---------------------------------------------------------------------------
# Part 6 — Self-reflection
# ---------------------------------------------------------------------------
def part6(model):
    print("\n" + "=" * 76)
    print(f"PART 6 — Draft -> critique -> revise with '{model}'")
    print("=" * 76)
    task = ("Explain what an API rate limit is to a non-technical manager. "
            "Use at most 25 words and no jargon.")
    draft, _ = ask(model, task, num_predict=150)
    critique, _ = ask(model,
                      f"Task: {task}\n\nDraft:\n{draft}\n\nCritique the draft against the task. "
                      "Check: (1) word count <= 25, (2) any jargon, (3) clarity. "
                      "List concrete problems only; if none, write 'NO ISSUES'.", num_predict=250)
    final, _ = ask(model,
                   f"Task: {task}\n\nDraft:\n{draft}\n\nCritique:\n{critique}\n\n"
                   "Rewrite the draft fixing every problem listed. Output only the rewrite.",
                   num_predict=150)
    wc = lambda t: len(t.split())
    print(f"DRAFT    ({wc(draft):>2} words): {draft[:200]}")
    print(f"CRITIQUE : {critique[:300].replace(chr(10), ' ')}")
    print(f"REVISED  ({wc(final):>2} words): {final[:200]}")
    print("\nReflection helps most when criteria are concrete and CHECKABLE (word limits, schema,")
    print("tests). A vague 'improve this' can degrade the answer; an external check (code that")
    print("counts words, unit tests, a retrieval check) is more reliable than self-judgment.")


def main():
    ap = argparse.ArgumentParser(description="Reasoning prompts lab")
    ap.add_argument("--no-llm", action="store_true", help="skip Parts 4-6 (Ollama)")
    ap.add_argument("--models", nargs="+", help="Ollama model(s); first one is used")
    ap.add_argument("--sc", type=int, default=5, help="self-consistency samples (0 = skip)")
    args = ap.parse_args()

    part1()
    part2()
    part3()
    if args.no_llm:
        return
    tags = installed_models()
    if tags is None:
        print("\n[!] Ollama not reachable (is `ollama serve` running?). Skipping Parts 4-6.")
        return
    model = args.models[0] if args.models else pick_model(tags)
    if not model:
        print("\n[!] No suitable chat model installed. Try: ollama pull llama3.2:3b")
        return
    part4(model, args.sc)
    part5(model)
    part6(model)


if __name__ == "__main__":
    main()
