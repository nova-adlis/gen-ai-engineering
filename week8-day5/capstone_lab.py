#!/usr/bin/env python3
"""
Week 8 Day 5 (Lesson 40) - Capstone lab: review an architecture, budget it, choose, and plan your exam.

Everything here is offline, standard-library only and DETERMINISTIC (fixed seeds, exact
arithmetic where possible).  There is no model call in this lab: the capstone is about
JUDGEMENT across the whole syllabus.

  Part 1  Architecture review.  A declarative spec of an enterprise assistant is checked by
          a rule-based "design linter" (one rule per lesson idea, tagged by exam domain and
          lesson).  Two specs: a typical first draft (v0) and a reviewed design (v1).
          The linter checks what the DESIGN DECLARES; it cannot prove behaviour.
  Part 2  Budgets.  Latency (why the sum of p95s is not the p95 of the sum), availability
          (serial dependencies, a fallback) and cost per resolved task as a range.
  Part 3  Decision matrix.  A weighted trade-off matrix and a sensitivity test: does the
          winner survive when the weights are wrong by +-40%?
  Part 4  Exam readiness.  The syllabus-to-domain map, an exam blueprint (largest-remainder
          allocation), the exact pass probability of a sample learner, how noisy a mock
          exam is per domain, and where the next study hour pays most.

HONESTY NOTES (read before quoting any number)
  * ALL specs, latencies, availabilities, prices, scores, weights, the learner's
    self-assessments, the exam length (60), the pass mark (70%) and the time-constants of
    learning are ASSUMED fixtures.  This study guide is vendor-neutral and does NOT define
    a real exam: do not read the pass probabilities as predictions about any real exam.
  * The domain weights (15/10/25/20/20/5/5) are from the study-guide brief.

Usage:
  python3 capstone_lab.py                # all parts
  python3 capstone_lab.py --parts 1,4    # some parts
"""
import argparse
import math
import random
import sys

# --------------------------------------------------------------------------
# Shared constants: exam domains, weights, lessons (from the README syllabus)
# --------------------------------------------------------------------------
DOMAINS = [
    # key, name, weight %, lesson numbers (1-40) taught in the guide
    ("FND", "AI Foundations",                15, list(range(1, 7))),
    ("PRM", "Prompt Engineering",            10, list(range(7, 11))),
    ("RAG", "RAG Engineering",               25, list(range(11, 21))),
    ("FTN", "Fine-Tuning & Model Adaptation", 20, list(range(21, 29))),
    ("AGT", "Agentic AI Engineering",        20, list(range(29, 37))),
    ("OPS", "LLMOps",                         5, [37, 38]),
    ("GOV", "Architecture & Governance",      5, [39, 40]),
]
DKEY = {k: (n, w, l) for k, n, w, l in DOMAINS}


def wilson(k, n, z=1.96):
    """Wilson score interval for a binomial proportion."""
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def banner(title):
    print("\n" + "=" * 78)
    print(title)
    print("=" * 78)


# --------------------------------------------------------------------------
# PART 1 - Architecture review with a design linter
# --------------------------------------------------------------------------

def tool(name, writes=False, external=False, approval=False, idem=False, needed=True):
    return dict(name=name, writes=writes, external=external, approval=approval, idem=idem, needed=needed)


SPEC_V0 = dict(  # a typical first draft: it works in the demo
    name="v0 first draft",
    model=dict(pinned=False, fallback=False, max_output_tokens=1024, judge_pinned=False),
    prompt=dict(in_registry=False, structured_output=True, regression_cases=12, static_prefix_first=False),
    rag=dict(hybrid=True, reranker=False, acl_at_retrieval=False, index_versioned=False,
             recall_at_5=None, citations=True, freshness_sla_h=None),
    adaptation=dict(decision_record=False, finetuned=True, heldout_eval=True, license_checked=False),
    agent=dict(tools=[tool("lookup_account"), tool("search_kb"),
                      tool("issue_refund", writes=True),
                      tool("send_email", writes=True, external=True),
                      tool("update_address", writes=True, needed=False),
                      tool("write_memory", writes=True, needed=False)],
               step_cap=20, token_cap=None, checkpointing=False, mcp_pinned=False, memory_writes="open"),
    data=dict(private=True, untrusted_input=True),
    security=dict(secrets_in_prompt=True, output_sanitiser=False, adaptive_redteam_ci=False, provenance_rule=False),
    ops=dict(trace_fingerprint=False, pii_masking=False, tail_sampling=False, drift_monitor=False,
             release_gate="none", canary_control=False, rollback_s=900, burn_rate_alerts=False),
    gov=dict(risk_owner=False, system_card_complete=False, subgroup_eval=False, ai_act_classified=False,
             incident_contact=False, kill_switch=False),
    finops=dict(tag_enforcement=False, tenant_hourly_anomaly=False, unit_cost_range=False, showback=False),
)

SPEC_V1 = dict(  # after review
    name="v1 reviewed design",
    model=dict(pinned=True, fallback=True, max_output_tokens=600, judge_pinned=True),
    prompt=dict(in_registry=True, structured_output=True, regression_cases=240, static_prefix_first=True),
    rag=dict(hybrid=True, reranker=True, acl_at_retrieval=True, index_versioned=True,
             recall_at_5=0.81, citations=True, freshness_sla_h=24),   # recall below the 0.85 bar: an open finding
    adaptation=dict(decision_record=True, finetuned=False, heldout_eval=None, license_checked=None),
    agent=dict(tools=[tool("lookup_account"), tool("search_kb"),
                      tool("issue_refund", writes=True, approval=True, idem=True)],
               step_cap=8, token_cap=60_000, checkpointing=True, mcp_pinned=None, memory_writes="denied"),
    data=dict(private=True, untrusted_input=True),
    security=dict(secrets_in_prompt=False, output_sanitiser=True, adaptive_redteam_ci=True, provenance_rule=True),
    ops=dict(trace_fingerprint=True, pii_masking=True, tail_sampling=True, drift_monitor=True,
             release_gate="noninferiority", canary_control=True, rollback_s=60, burn_rate_alerts=True),
    gov=dict(risk_owner=True, system_card_complete=True, subgroup_eval=False, ai_act_classified=True,
             incident_contact=True, kill_switch=True),                # subgroup evaluation still missing: open finding
    finops=dict(tag_enforcement=True, tenant_hourly_anomaly=True, unit_cost_range=True, showback=True),
)


def trifecta_legs(s):
    ext = any(t["external"] for t in s["agent"]["tools"])
    return int(s["data"]["private"]) + int(s["data"]["untrusted_input"]) + int(ext)


def excess_tools(s):
    return [t["name"] for t in s["agent"]["tools"] if not t["needed"]]


def write_tools(s):
    return [t for t in s["agent"]["tools"] if t["writes"]]


# Each rule: (id, domain, lesson, description, check).  check(spec) -> True / False / None (not applicable)
RULES = [
    ("F1", "FND", 38, "Model pinned to a snapshot (no floating alias)", lambda s: s["model"]["pinned"]),
    ("F2", "FND", 38, "Fallback model or degraded mode exists", lambda s: s["model"]["fallback"]),
    ("F3", "FND", 2,  "Output tokens capped (context and cost budget)", lambda s: s["model"]["max_output_tokens"] is not None),
    ("F4", "FND", 38, "LLM judge version pinned", lambda s: s["model"]["judge_pinned"]),
    ("P1", "PRM", 38, "Prompts versioned in a registry", lambda s: s["prompt"]["in_registry"]),
    ("P2", "PRM", 9,  "Structured output with validation", lambda s: s["prompt"]["structured_output"]),
    ("P3", "PRM", 10, "Prompt regression suite >= 100 cases (threshold ASSUMED)", lambda s: s["prompt"]["regression_cases"] >= 100),
    ("P4", "PRM", 38, "Static prefix first (cache-friendly prompt order)", lambda s: s["prompt"]["static_prefix_first"]),
    ("R1", "RAG", 14, "Hybrid search plus reranker", lambda s: s["rag"]["hybrid"] and s["rag"]["reranker"]),
    ("R2", "RAG", 16, "Access control enforced at retrieval (not after generation)", lambda s: s["rag"]["acl_at_retrieval"]),
    ("R3", "RAG", 38, "Index versioned (blue/green, rollback)", lambda s: s["rag"]["index_versioned"]),
    ("R4", "RAG", 19, "Retrieval recall@5 measured and >= 0.85 (bar ASSUMED)",
     lambda s: s["rag"]["recall_at_5"] is not None and s["rag"]["recall_at_5"] >= 0.85),
    ("R5", "RAG", 19, "Citations required in answers", lambda s: s["rag"]["citations"]),
    ("R6", "RAG", 20, "Freshness SLA defined for the corpus", lambda s: s["rag"]["freshness_sla_h"] is not None),
    ("M1", "FTN", 21, "Adaptation decision recorded (prompt/RAG first, then fine-tune)", lambda s: s["adaptation"]["decision_record"]),
    ("M2", "FTN", 24, "If fine-tuned: held-out eval and licence check",
     lambda s: None if not s["adaptation"]["finetuned"] else bool(s["adaptation"]["heldout_eval"] and s["adaptation"]["license_checked"])),
    ("A1", "AGT", 39, "At most two legs of the lethal trifecta", lambda s: trifecta_legs(s) <= 2),
    ("A2", "AGT", 39, "No tools beyond what the task needs", lambda s: len(excess_tools(s)) == 0),
    ("A3", "AGT", 29, "Write tools are idempotent (keys)", lambda s: all(t["idem"] for t in write_tools(s))),
    ("A4", "AGT", 39, "Write tools with money or data impact need approval",
     lambda s: all(t["approval"] for t in write_tools(s))),
    ("A5", "AGT", 29, "Step cap and token cap on the agent loop", lambda s: s["agent"]["step_cap"] is not None and s["agent"]["token_cap"] is not None),
    ("A6", "AGT", 31, "State checkpointed (resumable, at-least-once safe)", lambda s: s["agent"]["checkpointing"]),
    ("A7", "AGT", 35, "MCP servers pinned and scoped",
     lambda s: None if s["agent"]["mcp_pinned"] is None else s["agent"]["mcp_pinned"]),
    ("A8", "AGT", 30, "Memory writes denied or reviewed", lambda s: s["agent"]["memory_writes"] in ("denied", "review")),
    ("O1", "OPS", 37, "Traces carry the bundle fingerprint", lambda s: s["ops"]["trace_fingerprint"]),
    ("O2", "OPS", 37, "PII masked before traces are stored", lambda s: s["ops"]["pii_masking"]),
    ("O3", "OPS", 37, "Tail-based sampling (keep errors and slow traces)", lambda s: s["ops"]["tail_sampling"]),
    ("O4", "OPS", 37, "Drift monitors on inputs and outputs", lambda s: s["ops"]["drift_monitor"]),
    ("O5", "OPS", 38, "Release gate is a non-inferiority test", lambda s: s["ops"]["release_gate"] == "noninferiority"),
    ("O6", "OPS", 38, "Canary with a concurrent control", lambda s: s["ops"]["canary_control"]),
    ("O7", "OPS", 38, "Rollback within 120 s (alias/flag flip)", lambda s: s["ops"]["rollback_s"] <= 120),
    ("O8", "OPS", 37, "Burn-rate alerts on SLOs", lambda s: s["ops"]["burn_rate_alerts"]),
    ("G1", "GOV", 39, "No secrets in prompts", lambda s: not s["security"]["secrets_in_prompt"]),
    ("G2", "GOV", 39, "Output sanitiser (links, images, markup)", lambda s: s["security"]["output_sanitiser"]),
    ("G3", "GOV", 39, "Adaptive red-team suite in CI", lambda s: s["security"]["adaptive_redteam_ci"]),
    ("G4", "GOV", 39, "Provenance rule for actions derived from untrusted text", lambda s: s["security"]["provenance_rule"]),
    ("G5", "GOV", 39, "Risk owner named and system card complete", lambda s: s["gov"]["risk_owner"] and s["gov"]["system_card_complete"]),
    ("G6", "GOV", 39, "Subgroup (language/segment) evaluation with intervals", lambda s: s["gov"]["subgroup_eval"]),
    ("G7", "GOV", 39, "AI Act classification done and incident contact named", lambda s: s["gov"]["ai_act_classified"] and s["gov"]["incident_contact"]),
    ("G8", "GOV", 38, "Kill switch rehearsed", lambda s: s["gov"]["kill_switch"]),
    ("G9", "GOV", 39, "Tag enforcement at the gateway (cost allocation)", lambda s: s["finops"]["tag_enforcement"]),
    ("G10", "GOV", 39, "Per-tenant hourly anomaly detector", lambda s: s["finops"]["tenant_hourly_anomaly"]),
    ("G11", "GOV", 39, "Unit cost reported as a range; showback before chargeback",
     lambda s: s["finops"]["unit_cost_range"] and s["finops"]["showback"]),
]


def mark(v):
    return "pass" if v is True else ("FAIL" if v is False else " n/a")


def part1():
    banner("PART 1 - Architecture review: a design linter over a declared spec")
    print("Subject: a bank's customer-support assistant (policy Q&A with RAG, account lookup, refunds).  Two specs: a first draft (v0) and a reviewed design (v1).")
    print("The linter checks what the design DECLARES.  Thresholds (100 regression cases, recall@5 0.85, rollback 120 s) are ASSUMED.\n")
    for s in (SPEC_V0, SPEC_V1):
        print(f"  {s['name']:<22} trifecta legs: {trifecta_legs(s)}   excess tools: {', '.join(excess_tools(s)) or '-'}   write tools: {len(write_tools(s))}")
    print()
    print(f"  {'rule':<5} {'domain':<7} {'lesson':>6}  {'check':<66} {'v0':>5} {'v1':>5}")
    res = {}
    for rid, dom, les, desc, fn in RULES:
        a, b = fn(SPEC_V0), fn(SPEC_V1)
        res[rid] = (dom, a, b)
        print(f"  {rid:<5} {dom:<7} {les:>6}  {desc:<66} {mark(a):>5} {mark(b):>5}")
    print("\nPass rate by exam domain (n/a rules are excluded):")
    print(f"  {'domain':<32} {'weight':>6}   {'v0':>9}   {'v1':>9}")
    tot = {0: [0, 0], 1: [0, 0]}
    for key, name, w, _ in DOMAINS:
        row = []
        for i in (1, 2):
            vals = [v[i] for r, v in res.items() if v[0] == key and v[i] is not None]
            row.append((sum(1 for x in vals if x), len(vals)))
            tot[i - 1][0] += row[-1][0]
            tot[i - 1][1] += row[-1][1]
        print(f"  {name:<32} {w:>5}%   {row[0][0]:>3}/{row[0][1]:<3} {row[0][0]/row[0][1]*100:>3.0f}%   {row[1][0]:>3}/{row[1][1]:<3} {row[1][0]/row[1][1]*100:>3.0f}%")
    print(f"  {'ALL (unweighted)':<32} {'':>6}   {tot[0][0]:>3}/{tot[0][1]:<3} {tot[0][0]/tot[0][1]*100:>3.0f}%   {tot[1][0]:>3}/{tot[1][1]:<3} {tot[1][0]/tot[1][1]*100:>3.0f}%")
    print("\nOpen findings in v1 (the backlog):")
    for rid, dom, les, desc, fn in RULES:
        if fn(SPEC_V1) is False:
            print(f"  {rid}: {desc}  (domain {dom}, lesson {les})")
    print("  -> a linter turns 'is it well designed?' into a list with owners; it cannot show that the controls WORK.  Every pass still needs evidence (a test, a trace, a measurement).")
    print("  -> n/a is not a pass: v1 has no fine-tuned model (M2) and no MCP server (A7), so those rules do not apply; write down WHY, because adding one later makes them apply.")


# --------------------------------------------------------------------------
# PART 2 - Budgets: latency, availability, cost per resolved task
# --------------------------------------------------------------------------
# stage: (name, median_ms, sigma of the log-normal)   ALL ASSUMED
STAGES = [("input guard", 25, 0.30), ("retrieval", 90, 0.50), ("rerank", 130, 0.40)]
ROUND = [("planning LLM call", 900, 0.50), ("tool call", 250, 0.80)]
FINAL = [("answer LLM call", 1400, 0.50), ("output checks", 40, 0.30)]
ROUNDS_DIST = [(0, 0.30), (1, 0.50), (2, 0.20)]     # tool rounds per request, ASSUMED
SLO_P95_MS = 7000                                   # ASSUMED
Z95 = 1.6449


def p95_stage(m, s):
    return m * math.exp(Z95 * s)


def sample_latency(rng, scale=None):
    scale = scale or {}
    t = 0.0

    def draw(name, m, s):
        return m * scale.get(name, 1.0) * math.exp(s * rng.gauss(0, 1))
    for n, m, s in STAGES:
        t += draw(n, m, s)
    u, k = rng.random(), 0
    acc = 0.0
    for r, p in ROUNDS_DIST:
        acc += p
        if u < acc:
            k = r
            break
    for _ in range(k):
        for n, m, s in ROUND:
            t += draw(n, m, s)
    for n, m, s in FINAL:
        t += draw(n, m, s)
    return t


def pct(xs, q):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(q * len(xs)))]


def part2():
    banner("PART 2 - Budgets: latency, availability, cost per resolved task")
    # --- latency
    rng = random.Random(40)
    N = 100_000
    xs = [sample_latency(rng) for _ in range(N)]
    mean = sum(xs) / N
    worst_rounds = max(r for r, _ in ROUNDS_DIST)
    sum_p95 = sum(p95_stage(m, s) for _, m, s in STAGES) + worst_rounds * sum(p95_stage(m, s) for _, m, s in ROUND) \
        + sum(p95_stage(m, s) for _, m, s in FINAL)
    print(f"Latency: {len(STAGES)} pre-stages, 0-2 tool rounds (planning call + tool), a final call and checks (log-normal stages, ASSUMED).  {N:,} simulated requests.")
    print(f"  mean {mean:,.0f} ms   p50 {pct(xs, .5):,.0f}   p90 {pct(xs, .9):,.0f}   p95 {pct(xs, .95):,.0f}   p99 {pct(xs, .99):,.0f}   (SLO p95 <= {SLO_P95_MS:,} ms)")
    print(f"  'sum of every stage's p95, worst-case rounds' = {sum_p95:,.0f} ms  -> a budget built by adding p95s is {sum_p95/pct(xs, .95):.1f}x the real p95.")
    print("  Sensitivity of the REQUEST p95 to a 30% faster stage (same random draws):")
    base = pct(xs, .95)
    rows = []
    for name in [n for n, _, _ in STAGES + ROUND + FINAL]:
        rng2 = random.Random(40)
        ys = [sample_latency(rng2, {name: 0.7}) for _ in range(N)]
        rows.append((base - pct(ys, .95), name))
    for d, name in sorted(rows, reverse=True):
        print(f"    {name:<20} p95 falls by {d:>6,.0f} ms ({d/base*100:>4.1f}%)")
    print("  -> optimise the stage that dominates the TAIL (large sigma and large median), not the one that is easiest to change.")

    # --- availability
    deps = [("API gateway + auth", 0.9995), ("LLM provider", 0.999), ("vector database", 0.9995),
            ("reranker service", 0.999), ("tool backend", 0.999), ("trace/telemetry (fail-open)", 0.999)]
    print("\nAvailability (ASSUMED monthly availabilities; failures treated as INDEPENDENT, which real outages often are not):")
    serial = 1.0
    for name, a in deps:
        if "fail-open" in name:
            continue                         # telemetry is fail-open: its outage does not take the service down
        serial *= a
    print(f"  serial chain of {len(deps)-1} hard dependencies (telemetry fails open): {serial*100:.3f}%  = {(1-serial)*43200:,.0f} min/month down (30 days)")
    llm_a, fb_a = 0.999, 0.999
    with_fb = serial / llm_a * (1 - (1 - llm_a) * (1 - fb_a))
    print(f"  with a second model route (degraded but available): {with_fb*100:.3f}%  = {(1-with_fb)*43200:,.0f} min/month down")
    with_both = serial / llm_a / 0.999 * (1 - (1 - llm_a) * (1 - fb_a))
    print(f"  with a second model route AND a graceful rerank skip: {with_both*100:.3f}%  = {(1-with_both)*43200:,.0f} min/month down")
    print("  -> each hard dependency subtracts from the product; the cheapest gains are degraded modes (skip an optional stage, fall back to a smaller model), not a better SLA from one vendor.")

    # --- cost per resolved task
    p_in, p_out = 3.0 / 1e6, 15.0 / 1e6             # ASSUMED $ per token
    static, dyn, out = 4500, 1500, 400              # tokens
    hit = 0.95                                      # ASSUMED cache hit share on the static prefix
    read, write = 0.10, 1.25                        # multipliers (Lesson 38: Anthropic docs)
    prefix_cost = static * p_in * (hit * read + (1 - hit) * write)
    call = prefix_cost + dyn * p_in + out * p_out
    mean_rounds = sum(r * p for r, p in ROUNDS_DIST)
    llm_calls = 1 + mean_rounds                     # one answer call + one planning call per tool round
    llm = llm_calls * call
    infra = 0.0004 + 0.0003 + 0.0010                # embedding + rerank + vector search + platform per request, ASSUMED
    judge = 0.02 * 0.012                            # 2% of requests judged at $0.012
    per_req = llm + infra + judge
    n_j, ok = 2000, 1720                            # judged requests and passes (ASSUMED)
    lo, hi = wilson(ok, n_j)
    ps = ok / n_j
    print(f"\nCost per resolved task (ASSUMED $3/$15 per M tokens, 4,500-token static prefix at a 95% cache hit, {llm_calls:.1f} LLM calls per request on average):")
    print(f"  per request: LLM ${llm:.4f} + retrieval/platform ${infra:.4f} + judging ${judge:.4f} = ${per_req:.4f}")
    print(f"  judged success {ok}/{n_j} = {ps*100:.1f}%  (95% Wilson [{lo*100:.1f}, {hi*100:.1f}])")
    print(f"  cost per resolved task: ${per_req/ps:.4f}   range [${per_req/hi:.4f}, ${per_req/lo:.4f}]")
    nocache = (static * p_in + dyn * p_in + out * p_out) * llm_calls + infra + judge
    print(f"  without caching: ${nocache:.4f} per request (${nocache/ps:.4f} per resolved task) -> caching saves {(1-per_req/nocache)*100:.0f}% of the request cost on these assumptions")
    print(f"  at a failure cost H = $0.50 per failed task (ASSUMED), all-in cost per request = ${per_req + (1-ps)*0.50:.4f}: failures cost {(1-ps)*0.50/per_req:.1f}x the model bill.")


# --------------------------------------------------------------------------
# PART 3 - Decision matrix with sensitivity analysis
# --------------------------------------------------------------------------
CRITERIA = [("accuracy", 0.22), ("freshness", 0.12), ("cost/task", 0.14),
            ("latency", 0.08), ("security (5=low risk)", 0.16), ("operability", 0.10),
            ("time to market", 0.08), ("governance", 0.10)]
OPTIONS = {
    "A prompt only":                  [2, 1, 5, 5, 4, 5, 5, 3],
    "B RAG + 3 read/guarded tools":   [4, 5, 4, 3, 3, 4, 4, 4],
    "C fine-tuned small model + RAG": [4, 4, 4, 5, 3, 2, 2, 3],
    "D multi-agent supervisor":       [4, 4, 2, 2, 2, 2, 2, 3],
}


def part3():
    banner("PART 3 - Decision matrix: choose the architecture, then test the choice")
    print("Option scores (1-5, ASSUMED by me for this fixture) and criterion weights (ASSUMED; they sum to 1.0):")
    print("  weights  " + ", ".join(f"{n} {x:.2f}" for n, x in CRITERIA) + "  (security: 5 = lowest risk; ttm = time to market)")
    names = [c for c, _ in CRITERIA]
    w = [x for _, x in CRITERIA]
    assert abs(sum(w) - 1) < 1e-9
    print(f"  {'option':<34}" + "".join(f"{n:>9}" for n in ("accuracy", "fresh", "cost", "latency", "security", "ops", "ttm", "gov")) + "   weighted")
    base = {}
    for o, sc in OPTIONS.items():
        base[o] = sum(a * b for a, b in zip(sc, w))
        print(f"  {o:<34}" + "".join(f"{x:>9}" for x in sc) + f"   {base[o]:>7.2f}")
    order = sorted(base, key=base.get, reverse=True)
    print(f"  ranking: {' > '.join(o[0] for o in order)}   margin first-second: {base[order[0]]-base[order[1]]:.2f}")
    rng = random.Random(4)
    T = 20_000
    wins = {o: 0 for o in OPTIONS}
    for _ in range(T):
        ww = [x * math.exp(rng.uniform(-0.4, 0.4) * 1.0) for x in w]     # each weight scaled by up to +-40% (log-uniform-ish)
        s = sum(ww)
        ww = [x / s for x in ww]
        best = max(OPTIONS, key=lambda o: sum(a * b for a, b in zip(OPTIONS[o], ww)))
        wins[best] += 1
    print(f"\nSensitivity: {T:,} random re-weightings (each weight scaled by e^U(-0.4,0.4), renormalised) - how often is each option first?")
    for o in order:
        print(f"  {o:<34} {wins[o]/T*100:>5.1f}%")
    wins2 = {o: 0 for o in OPTIONS}
    for _ in range(T):
        ww = [x * math.exp(rng.uniform(-0.4, 0.4)) for x in w]
        s2 = sum(ww)
        ww = [x / s2 for x in ww]
        tot = {}
        for o, sc in OPTIONS.items():
            noisy = [min(5, max(1, v + rng.choices((-1, 0, 1), (0.15, 0.70, 0.15))[0])) for v in sc]
            tot[o] = sum(a * b for a, b in zip(noisy, ww))
        wins2[max(tot, key=tot.get)] += 1
    print("\nSame test, and ALSO each score moved by -1/0/+1 with probabilities 15%/70%/15% (clamped to 1-5): your scores are opinions too.")
    for o in order:
        print(f"  {o:<34} {wins2[o]/T*100:>5.1f}%")
    # one-at-a-time: weight of security 0 -> what wins?
    print("\nOne criterion removed at a time (weight set to 0, the rest renormalised): who wins?")
    for i, (cname, _) in enumerate(CRITERIA):
        ww = [0 if j == i else x for j, x in enumerate(w)]
        s = sum(ww)
        ww = [x / s for x in ww]
        best = max(OPTIONS, key=lambda o: sum(a * b for a, b in zip(OPTIONS[o], ww)))
        flag = "" if best == order[0] else "   <- the winner changes"
        print(f"  without {cname:<22} {best}{flag}")
    print("  -> a matrix is a way to make assumptions ARGUABLE, not a measurement: report the winner AND how often it survives plausible disagreement, and re-score with measured data (evals, a pilot).")


# --------------------------------------------------------------------------
# PART 4 - Exam readiness
# --------------------------------------------------------------------------
EXAM_Q = 60            # ASSUMED exam length
PASS = 0.70            # ASSUMED pass mark
# sample learner's current accuracy per domain (ASSUMED persona "Sam") and learning time-constants in hours (ASSUMED)
P0 = {"FND": 0.85, "PRM": 0.80, "RAG": 0.70, "FTN": 0.60, "AGT": 0.65, "OPS": 0.55, "GOV": 0.50}
TAU = {"FND": 12, "PRM": 10, "RAG": 25, "FTN": 30, "AGT": 28, "OPS": 15, "GOV": 18}
STUDY_H = 30


def largest_remainder(total, weights):
    raw = [total * w / sum(weights) for w in weights]
    base = [int(x) for x in raw]
    rem = sorted(range(len(raw)), key=lambda i: raw[i] - base[i], reverse=True)
    for i in rem[: total - sum(base)]:
        base[i] += 1
    return base


def binom_pmf(n, p):
    return [math.comb(n, k) * p ** k * (1 - p) ** (n - k) for k in range(n + 1)]


def conv(a, b):
    out = [0.0] * (len(a) + len(b) - 1)
    for i, x in enumerate(a):
        for j, y in enumerate(b):
            out[i + j] += x * y
    return out


def pass_prob(qs, ps, pass_frac=PASS):
    pmf = [1.0]
    for n, p in zip(qs, ps):
        pmf = conv(pmf, binom_pmf(n, p))
    need = math.ceil(pass_frac * sum(qs) - 1e-9)
    return sum(pmf[need:])


def learned(p0, tau, h):
    return 1 - (1 - p0) * math.exp(-h / tau)


def part4():
    banner("PART 4 - Exam readiness: blueprint, pass probability, noisy mock exams, where the next hour pays")
    weights = [w for _, _, w, _ in DOMAINS]
    qs = largest_remainder(EXAM_Q, weights)
    print(f"Syllabus map (from the README) and an exam blueprint of {EXAM_Q} questions (largest-remainder allocation; length and the {PASS*100:.0f}% pass mark are ASSUMED):")
    print(f"  {'domain':<32} {'weight':>6} {'lessons':>8} {'lesson share':>12} {'lesson numbers':>15} {'questions':>10}")
    for (k, n, w, ls), q in zip(DOMAINS, qs):
        print(f"  {n:<32} {w:>5}% {len(ls):>8} {len(ls)/40*100:>11.1f}% {str(ls[0])+'-'+str(ls[-1]):>15} {q:>10}")
    print(f"  total {sum(weights)}% / {sum(len(d[3]) for d in DOMAINS)} lessons / {sum(qs)} questions.  Lesson share equals weight in every domain: the syllabus was allocated by weight.")
    for L in (40, 60, 100):
        print(f"  blueprint at {L:>3} questions: " + ", ".join(f"{k} {q}" for (k, *_), q in zip(DOMAINS, largest_remainder(L, weights))))

    ps0 = [P0[k] for k, *_ in DOMAINS]
    exp0 = sum(q * p for q, p in zip(qs, ps0))
    pp0 = pass_prob(qs, ps0)
    print(f"\nSample learner 'Sam' (self-assessed accuracy per domain is ASSUMED): " + ", ".join(f"{k} {P0[k]*100:.0f}%" for k, *_ in DOMAINS))
    print(f"  expected score {exp0:.1f}/{EXAM_Q} = {exp0/EXAM_Q*100:.1f}%   exact probability of reaching {PASS*100:.0f}% (need {math.ceil(PASS*EXAM_Q)} correct): {pp0*100:.1f}%")
    print(f"  SD of the total score: {math.sqrt(sum(q*p*(1-p) for q,p in zip(qs,ps0))):.1f} questions = {math.sqrt(sum(q*p*(1-p) for q,p in zip(qs,ps0)))/EXAM_Q*100:.1f} points: even with a fixed ability, one sitting is noisy.")

    print("\nHow noisy is a mock exam, by domain?  Standard error of an observed domain score (at Sam's true accuracy) and the chance a 3-question domain 'looks fine':")
    print(f"  {'domain':<32} {'questions':>9} {'true':>6} {'std error':>10}")
    for (k, n, w, _), q in zip(DOMAINS, qs):
        p = P0[k]
        print(f"  {n:<32} {q:>9} {p*100:>5.0f}% {math.sqrt(p*(1-p)/q)*100:>8.1f} pt")
    p = 0.50
    look_fine = sum(math.comb(3, k) * p ** k * (1 - p) ** (3 - k) for k in range(2, 4))
    print(f"  A domain with 3 questions and TRUE accuracy 50% scores 2/3 or better {look_fine*100:.0f}% of the time.")
    print(f"  Questions needed per domain to estimate accuracy within +-10 points (95%, worst case p = 0.5): {math.ceil(1.96**2*0.25/0.10**2)}.")
    print("  -> a 60-question mock cannot grade the small domains: use item banks or many mocks, and judge the domains by the weighted TOTAL and by what you got wrong and why.")

    print(f"\nWhere does the next hour pay?  Learning model p(h) = 1-(1-p0)*exp(-h/tau) with ASSUMED tau (hours) {TAU}.  Budget {STUDY_H} hours.")

    def evaluate(alloc):
        ps = [learned(P0[k], TAU[k], alloc[k]) for k, *_ in DOMAINS]
        return sum(q * p for q, p in zip(qs, ps)), pass_prob(qs, ps)
    keys = [k for k, *_ in DOMAINS]
    strategies = {}
    eq = {k: STUDY_H / 7 for k in keys}
    strategies["equal split"] = eq
    tot_l = sum(len(l) for *_, l in DOMAINS)
    strategies["by lesson count"] = {k: STUDY_H * len(DKEY[k][2]) / tot_l for k in keys}
    strategies["by exam weight"] = {k: STUDY_H * DKEY[k][1] / 100 for k in keys}
    # weakest first, 1 hour at a time
    al = {k: 0.0 for k in keys}
    for _ in range(STUDY_H):
        k = min(keys, key=lambda x: learned(P0[x], TAU[x], al[x]))
        al[k] += 1
    strategies["weakest domain first"] = al
    # greedy by marginal expected questions
    al = {k: 0.0 for k in keys}
    qd = dict(zip(keys, qs))
    for _ in range(STUDY_H):
        k = max(keys, key=lambda x: qd[x] * (learned(P0[x], TAU[x], al[x] + 1) - learned(P0[x], TAU[x], al[x])))
        al[k] += 1
    strategies["greedy (questions per hour)"] = al
    print(f"  {'strategy':<30} " + " ".join(f"{k:>5}" for k in keys) + "   expected   P(pass)")
    print(f"  {'(no study)':<30} " + " ".join(f"{0:>5.0f}" for _ in keys) + f"   {exp0/EXAM_Q*100:>6.1f}%  {pp0*100:>6.1f}%")
    for name, a in strategies.items():
        e, pp = evaluate(a)
        print(f"  {name:<30} " + " ".join(f"{a[k]:>5.1f}" for k in keys) + f"   {e/EXAM_Q*100:>6.1f}%  {pp*100:>6.1f}%")
    print("  -> the best allocation follows (questions at stake x room to improve) / (time to improve): the big, weak, learnable domains first; the 5% domains get few hours because 3 questions can move the score by at most 5 points.")
    print("  -> 'weakest first' over-invests in slow domains; 'by weight' ignores where you already are.  Re-run with YOUR scores (edit P0) after each practice exam.")

    print("\nGuessing arithmetic for a question with 4 options (no negative marking assumed):")
    for left, label in ((4, "no elimination"), (3, "one option ruled out"), (2, "two options ruled out")):
        print(f"  {label:<24} P(correct by a random pick) = {1/left*100:>4.1f}%")
    print("  -> never leave an answer blank when wrong answers cost nothing; flag, move on, and return with the remaining time.")


# --------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description="Week 8 Day 5 capstone lab (offline, deterministic)")
    ap.add_argument("--parts", default="1,2,3,4", help="comma-separated part numbers (default all)")
    args = ap.parse_args()
    want = {int(x) for x in args.parts.split(",") if x.strip()}
    fns = {1: part1, 2: part2, 3: part3, 4: part4}
    for i in sorted(want):
        fns[i]()
    print("\nDone.")


if __name__ == "__main__":
    sys.exit(main())
