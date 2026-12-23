#!/usr/bin/env python3
"""
Lab W2-D4: Structured Outputs and JSON Schemas
==============================================

OBJECTIVE
---------
Get machine-readable, VALID data out of an LLM — and understand the three levels
of reliability:

   Level 1  Ask nicely in the prompt            (no guarantee)
   Level 2  JSON mode                           (valid JSON syntax, any shape)
   Level 3  Schema-constrained decoding         (output must match YOUR schema)

and the two things even Level 3 does NOT give you: semantic correctness and
complete responses (truncation).

  Part 1  Build a mini JSON Schema validator. Run a "parsing pipeline"
          (extract -> parse -> validate) over realistic broken outputs.
  Part 2  Repair loop: feed validation errors back to the model and retry.
  Part 3  Constrained decoding in miniature: mask invalid tokens before sampling.
  Part 4  Semantic validation: schema-valid but WRONG values, and how to catch them.
  Part 5  (Ollama) Compare prompt-only vs JSON mode vs schema-constrained output on
          6 invoice texts: parse rate, schema-valid rate, field accuracy.

WHAT YOU SHOULD LEARN
---------------------
* Never `json.loads` raw model output and hope. Extract, parse, VALIDATE, handle failure.
* Constrained decoding guarantees SYNTAX and SCHEMA conformance, not truth.
* Schema design is prompt design: field names, descriptions, enums, required fields.
* Always check for truncation (finish reason = length) and budget retries.
* Add semantic/business validation and a human-review path for risky fields.

TECHNOLOGIES
------------
Python 3.9+ standard library only. Ollama (with `format` support) optional for Part 5.

USAGE
-----
    python3 structured_outputs_lab.py --no-llm
    python3 structured_outputs_lab.py
    python3 structured_outputs_lab.py --models qwen2.5:7b
"""

import argparse
import json
import random
import re
import urllib.error
import urllib.request
from collections import Counter

OLLAMA_URL = "http://localhost:11434"

# ---------------------------------------------------------------------------
# The schema we want the model to follow (a practical JSON Schema subset)
# ---------------------------------------------------------------------------
INVOICE_SCHEMA = {
    "type": "object",
    "properties": {
        "vendor": {"type": "string", "minLength": 1,
                   "description": "Company that issued the invoice"},
        "invoice_date": {"type": "string", "pattern": r"^\d{4}-\d{2}-\d{2}$",
                         "description": "ISO date YYYY-MM-DD"},
        "total": {"type": "number", "minimum": 0,
                  "description": "Total amount as a plain number, no currency symbol"},
        "currency": {"type": "string", "enum": ["USD", "EUR", "GBP"]},
        "paid": {"type": "boolean"},
    },
    "required": ["vendor", "invoice_date", "total", "currency", "paid"],
    "additionalProperties": False,
}


# ---------------------------------------------------------------------------
# PART 1 — Mini JSON Schema validator + parsing pipeline
# ---------------------------------------------------------------------------
def _type_ok(value, t):
    if t == "string":
        return isinstance(value, str)
    if t == "boolean":
        return isinstance(value, bool)
    if t == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if t == "number":  # bool is a subclass of int in Python: exclude it explicitly
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if t == "object":
        return isinstance(value, dict)
    if t == "array":
        return isinstance(value, list)
    if t == "null":
        return value is None
    return False


def validate(inst, schema, path="$"):
    """Return a list of human-readable errors (empty list = valid). Supports a useful subset."""
    errs = []
    t = schema.get("type")
    if t and not _type_ok(inst, t):
        return [f"{path}: expected {t}, got {type(inst).__name__} ({inst!r})"]
    if "enum" in schema and inst not in schema["enum"]:
        errs.append(f"{path}: {inst!r} not in {schema['enum']}")
    if isinstance(inst, str):
        if len(inst) < schema.get("minLength", 0):
            errs.append(f"{path}: string shorter than minLength {schema['minLength']}")
        if "pattern" in schema and not re.search(schema["pattern"], inst):
            errs.append(f"{path}: {inst!r} does not match pattern {schema['pattern']}")
    if isinstance(inst, (int, float)) and not isinstance(inst, bool):
        if "minimum" in schema and inst < schema["minimum"]:
            errs.append(f"{path}: {inst} < minimum {schema['minimum']}")
        if "maximum" in schema and inst > schema["maximum"]:
            errs.append(f"{path}: {inst} > maximum {schema['maximum']}")
    if isinstance(inst, dict):
        props = schema.get("properties", {})
        for key in schema.get("required", []):
            if key not in inst:
                errs.append(f"{path}: missing required property '{key}'")
        for key, val in inst.items():
            if key in props:
                errs += validate(val, props[key], f"{path}.{key}")
            elif schema.get("additionalProperties") is False:
                errs.append(f"{path}: unexpected property '{key}'")
    if isinstance(inst, list) and "items" in schema:
        for i, item in enumerate(inst):
            errs += validate(item, schema["items"], f"{path}[{i}]")
    return errs


def extract_json(raw):
    """
    Pull a JSON object out of messy model text: code fences, chatty preamble, trailing prose.
    Returns (obj, error). Never raises.
    """
    text = raw.strip()
    fence = re.search(r"```(?:json)?\s*(.*?)```", text, re.S | re.I)
    if fence:
        text = fence.group(1).strip()
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end == -1 or end < start:
        return None, "no JSON object found (truncated or not JSON)"
    try:
        return json.loads(text[start:end + 1]), None
    except json.JSONDecodeError as e:
        return None, f"invalid JSON syntax: {e.msg} at char {e.pos}"


def check(raw, schema):
    """The full pipeline: extract -> parse -> validate. Returns (obj_or_None, [errors])."""
    obj, err = extract_json(raw)
    if err:
        return None, [err]
    errs = validate(obj, schema)
    return (obj if not errs else None), errs


BROKEN_OUTPUTS = {
    "clean JSON": '{"vendor":"Acme","invoice_date":"2024-03-15","total":1250.5,"currency":"USD","paid":false}',
    "chatty + code fence": 'Sure! Here is the data:\n```json\n{"vendor":"Acme","invoice_date":"2024-03-15",'
                           '"total":1250.5,"currency":"USD","paid":false}\n```\nLet me know if you need more.',
    "trailing comma": '{"vendor":"Acme","invoice_date":"2024-03-15","total":1250.5,"currency":"USD","paid":false,}',
    "total is a string": '{"vendor":"Acme","invoice_date":"2024-03-15","total":"$1,250.50","currency":"USD","paid":false}',
    "missing field": '{"vendor":"Acme","invoice_date":"2024-03-15","total":1250.5,"currency":"USD"}',
    "bad enum + extra key": '{"vendor":"Acme","invoice_date":"15/03/2024","total":1250.5,"currency":"US Dollars",'
                            '"paid":false,"notes":"looks fine"}',
    "truncated (max_tokens)": '{"vendor":"Acme","invoice_date":"2024-03-15","total":1250.5,"curr',
}


def part1():
    print("=" * 76)
    print("PART 1 — Parse pipeline: extract -> parse -> validate")
    print("=" * 76)
    for name, raw in BROKEN_OUTPUTS.items():
        obj, errs = check(raw, INVOICE_SCHEMA)
        status = "VALID  " if obj else "INVALID"
        print(f"\n[{status}] {name}")
        for e in errs:
            print(f"          - {e}")
    print("\nSeven realistic outputs; only 2 pass. A production pipeline must handle ALL of")
    print("them (prompt-only extraction). Also note: 'truncated' must be detected by the")
    print("finish_reason (length), not guessed from the text.")


# ---------------------------------------------------------------------------
# PART 2 — Repair loop
# ---------------------------------------------------------------------------
def call_with_repair(llm, task_prompt, schema, max_retries=2, verbose=True):
    """
    Ask -> validate -> if invalid, send the exact errors back and ask again.
    Bounded retries (cost control!). Returns (obj_or_None, attempts_used).
    """
    prompt = task_prompt
    for attempt in range(1, max_retries + 2):
        raw = llm(prompt)
        obj, errs = check(raw, schema)
        if verbose:
            print(f"  attempt {attempt}: {'OK' if obj else 'FAILED: ' + '; '.join(errs)}")
        if obj:
            return obj, attempt
        prompt = (task_prompt + "\n\nYour previous reply was invalid:\n"
                  + "\n".join(f"- {e}" for e in errs)
                  + "\nReturn ONLY corrected JSON that satisfies the schema.")
    return None, max_retries + 1


def part2():
    print("\n" + "=" * 76)
    print("PART 2 — Repair loop (scripted flaky model)")
    print("=" * 76)
    replies = iter([BROKEN_OUTPUTS["total is a string"], BROKEN_OUTPUTS["clean JSON"]])
    obj, n = call_with_repair(lambda p: next(replies), "Extract the invoice.", INVOICE_SCHEMA)
    print(f"  => recovered after {n} attempts: {obj}")
    replies = iter([BROKEN_OUTPUTS["truncated (max_tokens)"]] * 3)
    obj, n = call_with_repair(lambda p: next(replies), "Extract the invoice.", INVOICE_SCHEMA)
    print(f"  => gave up after {n} attempts ({'recovered' if obj else 'route to human/dead-letter queue'})")
    print("\nRetries cost tokens and latency: cap them, log failures, and have a fallback path.")
    print("A truncated reply won't be fixed by retrying with the same max_tokens — raise the limit.")


# ---------------------------------------------------------------------------
# PART 3 — Constrained decoding in miniature
# ---------------------------------------------------------------------------
def part3():
    print("\n" + "=" * 76)
    print("PART 3 — Constrained decoding: mask tokens that would break the schema")
    print("=" * 76)
    vocab = ["USD", "EUR", "GBP", "usd", "dollars", "US", "$", "Euro", "pounds", "N/A", "The", "{"]
    allowed = {"USD", "EUR", "GBP"}  # what the schema's enum permits at this position
    rng = random.Random(5)
    n, temperature = 5000, 1.5

    def draw(mask):
        # Fake logits: the right tokens are favored but not certain (like a real model).
        logits = [3.0 if t in allowed else 1.5 for t in vocab]
        probs = [pow(2.718281828, l / temperature) if (not mask or t in allowed) else 0.0
                 for t, l in zip(vocab, logits)]
        return rng.choices(vocab, weights=probs)[0]

    for label, mask in (("unconstrained", False), ("constrained (mask)", True)):
        valid = sum(draw(mask) in allowed for _ in range(n)) / n
        print(f"  {label:<20} valid enum value: {valid:6.1%}")
    print("\nThe constrained sampler sets the probability of every disallowed token to 0 BEFORE")
    print("sampling. Real engines compile your JSON Schema into a grammar/state machine and mask")
    print("tokens at every step, so the output cannot violate syntax or schema.")
    print("It guarantees FORMAT, not FACTS: the model can still choose the wrong allowed value.")


# ---------------------------------------------------------------------------
# PART 4 — Semantic validation
# ---------------------------------------------------------------------------
def semantic_checks(inv, source_text):
    """Business rules that a schema cannot express. Return a list of warnings."""
    w = []
    if inv["total"] == 0:
        w.append("total is zero")
    # Cross-check against the source: the number must literally appear in the text.
    digits = re.sub(r"[^\d.]", "", str(inv["total"]))
    plain = source_text.replace(",", "")
    if not re.search(re.escape(str(inv["total"]).rstrip("0").rstrip(".")), plain) and digits not in plain:
        w.append(f"total {inv['total']} not found in source text (possible hallucination)")
    y, m, d = (int(x) for x in inv["invoice_date"].split("-"))
    if not (1 <= m <= 12 and 1 <= d <= 31):
        w.append("impossible calendar date")
    if inv["vendor"].lower() not in source_text.lower():
        w.append("vendor name not present in source text")
    return w


def part4():
    print("\n" + "=" * 76)
    print("PART 4 — Schema-valid does not mean correct")
    print("=" * 76)
    src = "Invoice from Acme Corp dated 2024-03-15. Total due: $1,250.50. Status: unpaid."
    cases = {
        "correct": {"vendor": "Acme Corp", "invoice_date": "2024-03-15", "total": 1250.5,
                    "currency": "USD", "paid": False},
        "wrong decimal place": {"vendor": "Acme Corp", "invoice_date": "2024-03-15", "total": 125050,
                                "currency": "USD", "paid": False},
        "invented vendor": {"vendor": "Initech", "invoice_date": "2024-03-15", "total": 1250.5,
                            "currency": "USD", "paid": False},
        "impossible date": {"vendor": "Acme Corp", "invoice_date": "2024-13-45", "total": 1250.5,
                            "currency": "USD", "paid": False},
    }
    print(f"Source: {src}\n")
    for name, inv in cases.items():
        schema_errs = validate(inv, INVOICE_SCHEMA)
        warns = semantic_checks(inv, src)
        print(f"  {name:<20} schema: {'valid' if not schema_errs else 'INVALID':<8} "
              f"semantic: {'OK' if not warns else '; '.join(warns)}")
    print("\nAll four pass the SCHEMA. Only cross-checks against the source and business rules catch")
    print("the rest — and even they miss errors (e.g., a wrong 'paid' flag). For high-stakes")
    print("fields add confidence signals, second-model verification, or human review.")


# ---------------------------------------------------------------------------
# PART 5 — Real model: prompt-only vs JSON mode vs schema-constrained
# ---------------------------------------------------------------------------
TEXTS = [
    ("Invoice from Acme Corp dated 2024-03-15. Total due: $1,250.50. Status: unpaid.",
     {"vendor": "Acme Corp", "invoice_date": "2024-03-15", "total": 1250.5, "currency": "USD", "paid": False}),
    ("Payment received with thanks! Globex GmbH, invoice date 2024-01-02, amount EUR 980.00 - PAID",
     {"vendor": "Globex GmbH", "invoice_date": "2024-01-02", "total": 980.0, "currency": "EUR", "paid": True}),
    ("Initech Ltd billed us GBP 45.99 on 2023-12-24; we haven't paid yet.",
     {"vendor": "Initech Ltd", "invoice_date": "2023-12-24", "total": 45.99, "currency": "GBP", "paid": False}),
    ("Umbrella Inc - 2024-02-29 - USD 12,000 - settled in full",
     {"vendor": "Umbrella Inc", "invoice_date": "2024-02-29", "total": 12000.0, "currency": "USD", "paid": True}),
    ("From: Stark Industries. Date: 2024-05-01. Amount owed 310.75 dollars. Not yet paid.",
     {"vendor": "Stark Industries", "invoice_date": "2024-05-01", "total": 310.75, "currency": "USD", "paid": False}),
    ("Wayne Enterprises invoice 2024-06-30 for 2,500 euros, paid by bank transfer yesterday.",
     {"vendor": "Wayne Enterprises", "invoice_date": "2024-06-30", "total": 2500.0, "currency": "EUR", "paid": True}),
]

PROMPT = ("Extract the invoice data from the text below as JSON with keys vendor, invoice_date "
          "(YYYY-MM-DD), total (number), currency (USD, EUR or GBP), paid (true/false).\n\n"
          "Text: {text}")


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
    ok = [m for m in models if m.get("size", 0) < max_bytes
          and not any(h in m["name"].lower() for h in ("embed", "bge", "minilm"))]
    ok.sort(key=lambda m: m.get("size", 0))
    return ok[len(ok) // 2]["name"] if ok else None  # a mid-sized one


def chat(model, prompt, fmt=None):
    body = {"model": model, "stream": False,
            "messages": [{"role": "user", "content": prompt}],
            "options": {"temperature": 0, "num_predict": 300}}
    if fmt is not None:
        body["format"] = fmt  # "json" = JSON mode; a dict = JSON Schema (constrained decoding)
    r = http_json("/api/chat", body)
    text = re.sub(r"<think>.*?</think>", "", r["message"]["content"], flags=re.S).strip()
    return text, r.get("done_reason")


def same(a, b):
    return all((abs(a[k] - b[k]) < 1e-6) if k == "total" else a[k] == b[k] for k in b)


def part5(model):
    print("\n" + "=" * 76)
    print(f"PART 5 — Three reliability levels on '{model}' (6 invoice texts, temperature 0)")
    print("=" * 76)
    chat(model, "Hi")  # warm-up
    modes = [("1 prompt only", None), ("2 JSON mode", "json"), ("3 schema-constrained", INVOICE_SCHEMA)]
    print(f"{'mode':<24}{'parsed':>8}{'schema-valid':>14}{'all fields correct':>20}")
    details = {}
    for label, fmt in modes:
        parsed = valid = correct = 0
        examples = []
        try:
            for text, gold in TEXTS:
                raw, reason = chat(model, PROMPT.format(text=text), fmt)
                obj, err = extract_json(raw)
                parsed += err is None
                errs = validate(obj, INVOICE_SCHEMA) if obj is not None else ["unparseable"]
                valid += not errs
                ok = not errs and same(obj, gold)
                correct += ok
                if not ok and len(examples) < 2:
                    examples.append((text[:40], (errs[0] if errs else f"wrong values: {obj}")[:90]))
        except urllib.error.HTTPError as e:
            print(f"{label:<24}  not supported by this Ollama version/model (HTTP {e.code})")
            continue
        n = len(TEXTS)
        print(f"{label:<24}{parsed:>5}/{n}{valid:>11}/{n}{correct:>17}/{n}")
        details[label] = examples
    for label, ex in details.items():
        for t, why in ex:
            print(f"   [{label}] {t!r}... -> {why}")
    print("\nTypical pattern: prompt-only is mostly fine on strong models but fails in odd ways;")
    print("JSON mode fixes syntax but not shape; schema mode fixes shape. 'All fields correct'")
    print("can still be < 100%: the model chose a valid-but-wrong value (e.g. paid flag).")
    print("(Requires an Ollama version that supports `format` with a JSON schema.)")


def main():
    ap = argparse.ArgumentParser(description="Structured outputs lab")
    ap.add_argument("--no-llm", action="store_true", help="skip Part 5 (Ollama)")
    ap.add_argument("--models", nargs="+", help="Ollama model (first one is used)")
    args = ap.parse_args()

    part1()
    part2()
    part3()
    part4()
    if args.no_llm:
        return
    tags = installed_models()
    if tags is None:
        print("\n[!] Ollama not reachable (is `ollama serve` running?). Skipping Part 5.")
        return
    model = args.models[0] if args.models else pick_model(tags)
    if not model:
        print("\n[!] No suitable chat model installed. Try: ollama pull llama3.2:3b")
        return
    part5(model)


if __name__ == "__main__":
    main()
