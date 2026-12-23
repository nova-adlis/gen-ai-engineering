#!/usr/bin/env python3
"""
Week 8 · Day 3 lab — Lifecycle and cost for LLM applications.
=============================================================
Python 3 standard library only.  Parts 1-7 are offline and DETERMINISTIC
(fixed seeds, no network); the lesson quotes the numbers.  Part 8 optionally
measures a REAL local model through Ollama.

WHAT IS REAL AND WHAT IS A STAND-IN (read this first)
-----------------------------------------------------
REAL code:  an immutable-version prompt registry with mutable aliases and a
  bundle fingerprint; a statistical release gate (paired non-inferiority test)
  evaluated by Monte-Carlo; canary-vs-control and before/after comparisons; a
  cost model with prompt-cache write/read multipliers and batch discount and a
  cache-timeline simulator; a router/cascade evaluator; a semantic cache with
  cosine similarity; cost-per-successful-task accounting; the Ollama timing
  wrapper in Part 8.
STAND-INS: every PRICE, every model "success curve", the traffic, the judge/
  verifier accuracy, the embedding geometry of the semantic cache, and every
  quality effect of a "lever" is ASSUMED by me.  The cache multipliers (write
  1.25x for 5 minutes or 2x for 1 hour, read 0.1x) and the batch discount
  (50%) come from the Anthropic documentation as read on 2026-12-17; they are
  model- and provider-dependent and change over time.  So the numbers show how
  each TECHNIQUE behaves under stated assumptions - never what your bill will
  be or how a real router performs.  Do the arithmetic again with your prices
  and your measured quality.

Run:   python3 lifecycle_cost_lab.py --no-llm
       python3 lifecycle_cost_lab.py --parts 4,5
       python3 lifecycle_cost_lab.py --parts 8 --models qwen2.5:7b   # real model
"""
import argparse
import hashlib
import json
import math
import operator
import random
import re
import time
import urllib.error
import urllib.request

# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------


def hr(title):
    print("\n" + "=" * 78 + "\n" + title + "\n" + "=" * 78)


def pct(sorted_vals, q):
    k = max(0, min(len(sorted_vals) - 1, math.ceil(q / 100 * len(sorted_vals)) - 1))
    return sorted_vals[k]


def binom(rng, n, p):
    """Binomial draw: exact for small n, normal approximation otherwise."""
    if n <= 40:
        return sum(1 for _ in range(n) if rng.random() < p)
    sd = math.sqrt(n * p * (1 - p))
    return max(0, min(n, int(round(rng.gauss(n * p, sd)))))


def sigmoid(x):
    return 1 / (1 + math.exp(-x))


# --------------------------------------------------------------------------
# PART 1 — Version everything together: registry, aliases, bundle, rollback
# --------------------------------------------------------------------------


class PromptRegistry:
    """Modelled on the semantics documented for the MLflow prompt registry:
    versions are IMMUTABLE (an edit creates a new version); an alias is a
    MUTABLE pointer to a version; a loader that resolves an alias caches the
    result for a time-to-live (the MLflow docs: alias loads 60 s by default)."""

    def __init__(self):
        self.versions = {}      # name -> list of (template, commit message)
        self.aliases = {}       # (name, alias) -> version number

    def register(self, name, template, message=""):
        v = self.versions.setdefault(name, [])
        v.append((template, message))
        return len(v)

    def set_alias(self, name, alias, version):
        assert 1 <= version <= len(self.versions[name])
        self.aliases[(name, alias)] = version

    def resolve(self, uri):
        """'prompts:/name/2' or 'prompts:/name@alias' -> (name, version)."""
        m = re.fullmatch(r"prompts:/([\w-]+)(?:/(\d+)|@([\w-]+))", uri)
        name, ver, alias = m.groups()
        if ver:
            return name, int(ver)
        if alias == "latest":
            return name, len(self.versions[name])
        return name, self.aliases[(name, alias)]

    def template(self, name, version):
        return self.versions[name][version - 1][0]


def fingerprint(bundle):
    """Short hash of everything that determines behaviour."""
    return hashlib.sha256(json.dumps(bundle, sort_keys=True).encode()).hexdigest()[:10]


def part1():
    hr("PART 1 — Version everything together: registry, aliases, bundle fingerprint, rollback")
    reg = PromptRegistry()
    reg.register("support", "You are a support agent. Be brief. {{question}}", "initial")
    reg.register("support", "You are a support agent. Be brief and cite the policy. {{question}}", "add citation")
    reg.register("support", "You are a support agent. Be brief, cite the policy, refuse refunds > 100. {{question}}", "limit")
    reg.set_alias("support", "production", 2)
    reg.set_alias("support", "staging", 3)
    print("Prompt registry: 3 immutable versions; aliases production -> v2, staging -> v3.")
    for uri in ["prompts:/support/1", "prompts:/support@production", "prompts:/support@staging", "prompts:/support@latest"]:
        n, v = reg.resolve(uri)
        print(f"  {uri:<32} -> version {v}: {reg.template(n, v)[:58]!r}")
    print("  An 'edit' of v2 is a NEW version (v4); v2 stays exactly as it was, so it can be re-evaluated or rolled back to.")

    def bundle(prompt_v, model="qwen2.5:7b", index="kb-2026-11", tools="tools-v3", temp=0.2, flags=("citations",)):
        return {"prompt": f"support@v{prompt_v}", "model": model, "index": index, "tool_definitions": tools,
                "params": {"temperature": temp}, "flags": list(flags)}

    a = bundle(2)
    variants = [("prompt v2 -> v3", bundle(3)), ("model qwen2.5:7b -> qwen2.5:14b", bundle(2, model="qwen2.5:14b")),
                ("re-index (kb-2026-12)", bundle(2, index="kb-2026-12")), ("tool description edit (tools-v4)", bundle(2, tools="tools-v4")),
                ("temperature 0.2 -> 0.7", bundle(2, temp=0.7)), ("feature flag off", bundle(2, flags=()))]
    print(f"\nBundle fingerprint of the production release: {fingerprint(a)}  = hash of prompt, model, index, tool definitions, parameters, flags")
    print(f"  {'change':<36}{'new fingerprint':<18}{'changed components'}")
    for name, b in variants:
        diff = [k for k in a if a[k] != b[k]]
        print(f"  {name:<36}{fingerprint(b):<18}{', '.join(diff)}")
    print("  -> a pipeline that gates only on 'prompt changed?' lets 5 of these 6 changes through unevaluated.")

    # rollback arithmetic by simulation
    rng = random.Random(7)
    rate_per_min, bad_share = 50, 0.20
    ttl_alias, redeploy = 60, 12 * 60       # seconds; redeploy time ASSUMED 12 min
    print(f"\nRollback speed: a bad release makes {bad_share*100:.0f}% of answers wrong at {rate_per_min} requests/min.")
    for name, secs in [("alias flip (loaders refresh within the 60 s alias cache)", ttl_alias),
                       ("rebuild and redeploy (ASSUMED 12 min)", redeploy)]:
        n = int(secs / 60 * rate_per_min)
        bad = sum(1 for _ in range(n) if rng.random() < bad_share)
        print(f"  {name:<58} ~{n:>4} requests served, {bad:>3} bad answers")
    print("  An alias move is fast because nothing is rebuilt - and risky for the same reason: restrict who may move "
          "'production',\n  log every move, and make the move trigger the same gate as any release.")


# --------------------------------------------------------------------------
# PART 2 — The release gate: what a test suite can and cannot certify
# --------------------------------------------------------------------------

POOL = [random.Random(2).betavariate(8, 2) for _ in range(2000)]   # per-task success prob, mean ~0.8


def gate_sim(rng, n, delta, sims, margin=0.03):
    naive = ni = 0
    for _ in range(sims):
        s = s2 = 0
        for _ in range(n):
            p = POOL[int(rng.random() * 2000)]
            q = min(1.0, max(0.0, p + delta))
            u = rng.random()
            a = q * (1 - p)
            d = 1 if u < a else (-1 if u < a + p * (1 - q) else 0)
            s += d
            s2 += d * d
        m = s / n
        se = math.sqrt(max((s2 / n - m * m) * n / (n - 1), 1e-12) / n)
        naive += m >= 0
        ni += (m - 1.645 * se) >= -margin
    return naive / sims * 100, ni / sims * 100


def part2():
    hr("PART 2 — The release gate: paired evaluation, noise, and non-inferiority")
    mean_p = sum(POOL) / len(POOL)
    var_d = 2 * sum(p * (1 - p) for p in POOL) / len(POOL)
    print(f"Baseline success about {mean_p*100:.0f}%.  Each task is run once on the baseline and once on the candidate; the per-task "
          f"difference d has variance about {var_d:.2f}\n(run-to-run noise), so the standard error of the mean difference is "
          f"sqrt({var_d:.2f}/N).")
    for n in (200, 800, 3200):
        print(f"  N = {n:>4} tasks -> standard error {math.sqrt(var_d/n)*100:.2f} points")
    need = (1.645 + 0.84) ** 2 * var_d / 0.03 ** 2
    print(f"To CERTIFY 'no worse than 3 points' with 80% power when the candidate is truly equal you need about "
          f"(1.645+0.84)^2 x {var_d:.2f} / 0.03^2 = {need:,.0f} paired tasks.")
    rng = random.Random(21)
    sims = 250
    print(f"\nShare of candidates that PASS (Monte Carlo, {sims} simulated evaluations per cell).  "
          "naive = 'mean score >= baseline';\nnon-inferiority = 'the one-sided 95% lower bound of (candidate - baseline) is >= -3 points'.")
    print(f"  {'true change':>12}{'N':>7}{'naive passes':>14}{'non-inferiority passes':>25}")
    res = {}
    for delta in (-0.06, -0.03, 0.0, 0.03):
        for n in (200, 800, 3200):
            a, b = gate_sim(rng, n, delta, sims)
            res[(delta, n)] = (a, b)
            print(f"  {delta*100:>+10.0f} pts{n:>7}{a:>13.0f}%{b:>24.0f}%")
    r = res
    print(f"  Reading: the naive gate is a coin flip on harmless changes ({r[(0.0,200)][0]:.0f}%, {r[(0.0,800)][0]:.0f}%, {r[(0.0,3200)][0]:.0f}% pass at N=200/800/3200) "
          f"and still passes a truly 3-point-worse\n  candidate {r[(-0.03,200)][0]:.0f}% of the time at N=200 (and a 6-point-worse one {r[(-0.06,200)][0]:.0f}%).  "
          f"The non-inferiority gate almost never passes real regressions, but with a small suite it also blocks\n  harmless changes "
          f"(a truly equal candidate passes {r[(0.0,200)][1]:.0f}% at N=200, {r[(0.0,3200)][1]:.0f}% at N=3200): you cannot certify a small margin with a small suite.  "
          f"Options: a larger suite,\n  a wider margin, less noise (temperature 0, repeated runs, better judges), or a canary.")


# --------------------------------------------------------------------------
# PART 3 — Rollout: canary vs control; before/after is confounded
# --------------------------------------------------------------------------


def part3():
    hr("PART 3 — Progressive rollout: canary vs concurrent control, and why before/after misleads")
    rng = random.Random(31)
    rate, p0, buckets, sims = 60, 0.85, 36, 300     # 60 req/min, 10-minute checks, 6 hours
    print(f"{rate} requests/min; control success {p0*100:.0f}%; a check every 10 minutes for 6 hours; the canary is stopped when the "
          f"two-proportion z < -2.58\n(and at least 30 canary requests).  {sims} simulated releases per row.")
    print(f"  {'true change':>12}{'canary share':>14}{'stopped':>9}{'median min to stop':>20}{'extra failures (mean)':>23}")
    for delta in (0.0, -0.03, -0.08):
        for f in (0.01, 0.05, 0.20):
            stops, times, harm = 0, [], []
            for _ in range(sims):
                nc = n0 = sc = s0 = 0
                stopped = None
                for b in range(1, buckets + 1):
                    k = round(rate * 10 * f)
                    nk = rate * 10 - k
                    sc += binom(rng, k, p0 + delta)
                    s0 += binom(rng, nk, p0)
                    nc += k
                    n0 += nk
                    if nc >= 30:
                        pc, pb = sc / nc, s0 / n0
                        pp = (sc + s0) / (nc + n0)
                        se = math.sqrt(pp * (1 - pp) * (1 / nc + 1 / n0))
                        if se > 0 and (pc - pb) / se < -2.58:
                            stopped = b * 10
                            break
                end_n = nc
                harm.append(end_n * max(0.0, -delta))
                if stopped:
                    stops += 1
                    times.append(stopped)
            times.sort()
            med = f"{pct(times, 50)}" if times else "-"
            print(f"  {delta*100:>+10.0f} pts{f*100:>13.0f}%{stops/sims*100:>8.0f}%{med:>20}{sum(harm)/sims:>23.1f}")
    print(f"  For comparison, a 100% rollout of an 8-point regression that is noticed after 60 minutes at {rate} requests/min harms "
          f"{rate*60*0.08:.0f} extra requests (arithmetic: {rate} x 60 x 0.08).")
    print("  Reading: a bigger canary share decides faster and exposes more users; a 1% canary cannot decide a 3-point regression within 6 hours "
          "(see the 'stopped' column).\n  With NO true change the false-stop rate is the price of repeated looking (a look every 10 minutes); "
          "use a stricter threshold or a fixed horizon if that matters.")

    # before/after confounded by traffic mix
    print("\nBefore/after vs concurrent control, for a release that changes NOTHING (the candidate equals the control).")
    print("Traffic gets harder in the evening: success 88% before 18:00, 80% after (ASSUMED mix effect).  Release at 18:00; compare 6 hours each side.")
    n_each = rate * 60 * 6
    sims2 = 500
    fa_ba = fa_cc = 0
    diffs_ba, diffs_cc = [], []
    for _ in range(sims2):
        sb = binom(rng, n_each, 0.88)
        sa = binom(rng, n_each, 0.80)
        pb, pa = sb / n_each, sa / n_each
        pp = (sb + sa) / (2 * n_each)
        se = math.sqrt(pp * (1 - pp) * 2 / n_each)
        diffs_ba.append(pa - pb)
        fa_ba += (pa - pb) / se < -2.58
        sc = binom(rng, n_each // 2, 0.80)
        s0 = binom(rng, n_each // 2, 0.80)
        pc, p00 = sc / (n_each // 2), s0 / (n_each // 2)
        pp = (sc + s0) / n_each
        se = math.sqrt(pp * (1 - pp) * 2 / (n_each // 2))
        diffs_cc.append(pc - p00)
        fa_cc += (pc - p00) / se < -2.58
    print(f"  before/after : mean estimated change {sum(diffs_ba)/sims2*100:+.1f} points; flagged as a regression in {fa_ba/sims2*100:.0f}% of releases")
    print(f"  canary vs control (50/50, same hours): mean estimated change {sum(diffs_cc)/sims2*100:+.1f} points; flagged in {fa_cc/sims2*100:.1f}% of releases")
    print("  -> time is a confounder: compare against a CONCURRENT control, and keep absolute SLOs as a second guard.")


# --------------------------------------------------------------------------
# PART 4 — Cost model and prompt caching
# --------------------------------------------------------------------------

PRICES = {"large": (3.00e-6, 15.00e-6), "small": (0.25e-6, 1.25e-6)}   # ASSUMED $/token (input, output)
WRITE_5M, WRITE_1H, READ, BATCH = 1.25, 2.0, 0.10, 0.50                # Anthropic docs, 2026-12-17 (model-dependent)
PROFILE = [(0, 60), (350, 60), (700, 180)]       # per call: (extra variable input tokens, output tokens)
USER_TOKENS = 120


def call_cost(model, fresh, cached=0, written=0, out=0, write_mult=WRITE_5M):
    pin, pout = PRICES[model]
    return fresh * pin + cached * pin * READ + written * pin * write_mult + out * pout


def cache_timeline(gap_s, n_req, prefix, ttl_s, write_mult, rng, min_cacheable=512, key_fn=None, model="large"):
    """Cost of n_req requests (3 model calls each) from one tenant with mean
    inter-arrival time gap_s, under prompt caching of the static prefix."""
    events = []
    t = 0.0
    for _ in range(n_req):
        t += rng.expovariate(1 / gap_s)
        for k, (var, out) in enumerate(PROFILE):
            events.append((t + 3 * k, var, out))
    events.sort()
    last_t, last_key = -1e18, None
    cost = hits = calls = 0
    for now, var, out in events:
        calls += 1
        fresh = USER_TOKENS + var
        if prefix < min_cacheable or ttl_s == 0:
            cost += call_cost(model, fresh + prefix, out=out)
            continue
        key = key_fn(now) if key_fn else "static"
        if key == last_key and now - last_t <= ttl_s:
            cost += call_cost(model, fresh, cached=prefix, out=out)
            hits += 1
        else:
            cost += call_cost(model, fresh, written=prefix, out=out, write_mult=write_mult)
        last_t, last_key = now, key
    return cost / n_req * 1000, hits / calls


def part4():
    hr("PART 4 — Cost model and prompt caching (ASSUMED prices; multipliers from the provider documentation)")
    pin, pout = PRICES["large"]
    sin, sout = PRICES["small"]
    print(f"ASSUMED prices per million tokens: large ${pin*1e6:.2f} in / ${pout*1e6:.2f} out; small ${sin*1e6:.2f} / ${sout*1e6:.2f}.")
    print(f"Documented multipliers (Anthropic, read 2026-12-17; model-dependent): cache write 5 min x{WRITE_5M}, 1 hour x{WRITE_1H}, "
          f"cache read x{READ}, batch x{BATCH}.")
    print(f"Request = 3 model calls; every call carries a static prefix (tools + system prompt) plus {USER_TOKENS} user tokens plus "
          f"{[v for v, _ in PROFILE]} tokens of growing context; outputs {[o for _, o in PROFILE]} tokens.")
    h_star = (WRITE_5M - 1) / (WRITE_5M - READ)
    print(f"Break-even: a 5-minute cache pays off when the hit share h satisfies {WRITE_5M}(1-h) + {READ}h < 1, i.e. h > {h_star:.3f} "
          f"(with a 1-hour cache: h > {(WRITE_1H-1)/(WRITE_1H-READ):.3f}).")
    rng = random.Random(41)
    P = 3000
    base, _ = cache_timeline(60, 2000, P, 0, 1, random.Random(1))
    print(f"\nStatic prefix {P} tokens.  Cost per 1,000 requests for one tenant (2,000 requests simulated; mean gap between that tenant's requests):")
    print(f"  {'mean gap':>10}{'no cache':>10}{'5-min cache':>13}{'hit share':>11}{'saving':>8}{'1-h cache':>11}{'hit share':>11}{'saving':>8}")
    for gap in (10, 60, 240, 600, 1800):
        c5, h5 = cache_timeline(gap, 2000, P, 300, WRITE_5M, random.Random(gap))
        c1, h1 = cache_timeline(gap, 2000, P, 3600, WRITE_1H, random.Random(gap))
        b, _ = cache_timeline(gap, 2000, P, 0, 1, random.Random(gap))
        print(f"  {gap:>8} s{b:>10.2f}{c5:>13.2f}{h5*100:>10.0f}%{(1-c5/b)*100:>7.0f}%{c1:>11.2f}{h1*100:>10.0f}%{(1-c1/b)*100:>7.0f}%")
    print("  (dollars per 1,000 requests)  -> low-traffic tenants get little from a 5-minute cache; a 1-hour cache costs more to write but "
          "keeps hitting.")
    gap = 60
    b, _ = cache_timeline(gap, 2000, P, 0, 1, random.Random(5))
    good, hg = cache_timeline(gap, 2000, P, 300, WRITE_5M, random.Random(5))
    bad, hb = cache_timeline(gap, 2000, P, 300, WRITE_5M, random.Random(5), key_fn=lambda now: int(now))   # timestamp at the top of the prompt
    short, hs = cache_timeline(gap, 2000, 400, 300, WRITE_5M, random.Random(5))
    short_b, _ = cache_timeline(gap, 2000, 400, 0, 1, random.Random(5))
    print(f"\nWhat breaks caching (mean gap {gap} s, 3,000-token prefix unless stated):")
    print(f"  no cache                                            ${b:>7.2f} per 1,000 requests")
    print(f"  prefix is static                                    ${good:>7.2f}  (hit share {hg*100:.0f}%)")
    print(f"  a timestamp/request id at the TOP of the prompt     ${bad:>7.2f}  (hit share {hb*100:.0f}%)  <- every call pays the write premium")
    print(f"  prefix of only 400 tokens (below the minimum)       ${short:>7.2f}  vs ${short_b:.2f} uncached  (hit share {hs*100:.0f}%; silently not cached)")
    print("  Also invalidating: editing a tool definition (it sits first in the prefix order tools -> system -> messages) clears everything after it.")


# --------------------------------------------------------------------------
# PART 5 — Routing and cascades
# --------------------------------------------------------------------------


def part5():
    hr("PART 5 — Model routing and cascades (success curves are ASSUMED stand-ins)")
    rng = random.Random(51)
    N = 20000
    tasks = [rng.betavariate(2, 3) for _ in range(N)]          # task difficulty in [0, 1]
    p_small = lambda d: 0.97 * sigmoid(-(d - 0.55) * 8)
    p_large = lambda d: 0.98 * sigmoid(-(d - 0.85) * 8)
    TOK_IN, TOK_OUT = 3500, 300
    c_large = call_cost("large", TOK_IN, out=TOK_OUT)
    c_small = call_cost("small", TOK_IN, out=TOK_OUT)
    c_ver = call_cost("small", 600, out=20)       # a verifier call that reads question + answer
    print(f"Per request ({TOK_IN} input + {TOK_OUT} output tokens, ASSUMED prices): large ${c_large:.5f}, small ${c_small:.5f} "
          f"(ratio {c_large/c_small:.0f}x); verifier call ${c_ver:.5f}.")
    qs = sum(p_small(d) for d in tasks) / N
    ql = sum(p_large(d) for d in tasks) / N
    print(f"Success if every task goes to small: {qs*100:.1f}%; to large: {ql*100:.1f}%.  (Quality gap to recover: {(ql-qs)*100:.1f} points.)\n")
    print(f"  {'policy':<40}{'success':>9}{'to large':>10}{'$/1k req':>10}{'$/1k successes':>16}{'gap recovered':>15}")

    def row(name, q, share_large, cost):
        rec = (q - qs) / (ql - qs) * 100
        print(f"  {name:<40}{q*100:>8.1f}%{share_large*100:>9.0f}%{cost*1000:>10.2f}{cost/q*1000:>16.2f}{rec:>14.0f}%")
    row("all small", qs, 0, c_small)
    row("all large", ql, 1, c_large)
    for sigma, tau in [(0.10, 0.45), (0.25, 0.45), (0.25, 0.30), (0.60, 0.45)]:
        rr = random.Random(52)
        tot = lg = 0
        for d in tasks:
            est = d + rr.gauss(0, sigma)
            if est > tau:
                tot += p_large(d); lg += 1
            else:
                tot += p_small(d)
        share = lg / N
        row(f"router noise {sigma:.2f}, threshold {tau:.2f}", tot / N, share, share * c_large + (1 - share) * c_small)
    for share in (0.40,):
        rr = random.Random(54)
        tot = 0
        for d in tasks:
            tot += p_large(d) if rr.random() < share else p_small(d)
        row(f"random split, {share*100:.0f}% to large (no router)", tot / N, share, share * c_large + (1 - share) * c_small)
    # cascade with an imperfect verifier
    for tpr, fpr in [(0.90, 0.20), (0.90, 0.50)]:
        rc = random.Random(53)
        tot = lg = 0
        for d in tasks:
            ok_small = rc.random() < p_small(d)
            accept = rc.random() < (tpr if ok_small else fpr)
            if accept:
                tot += ok_small
            else:
                lg += 1
                tot += rc.random() < p_large(d)
        share = lg / N
        row(f"cascade, verifier accepts good {tpr*100:.0f}% / bad {fpr*100:.0f}%", tot / N, share, c_small + c_ver + share * c_large)
    print("  Reading: a router that sees difficulty only through noise recovers part of the gap; as the noise grows it approaches the random split "
          "of the same share. A cascade's\n  quality is capped by its verifier (accepted bad answers are lost) and it pays the small model and the verifier on every request.  "
          "Note that\n  even '$/1k successes' favours all-small, because it ignores what a failed task costs: the choice needs a quality floor or a failure cost (Part 7).")


# --------------------------------------------------------------------------
# PART 6 — Semantic cache: hits, and wrong hits
# --------------------------------------------------------------------------


def part6():
    hr("PART 6 — Semantic cache: cosine-similarity threshold, hit rate and WRONG hits (embedding geometry is a stand-in)")
    rng = random.Random(61)
    dim = 12

    def unit(v):
        n = math.sqrt(sum(x * x for x in v))
        return [x / n for x in v]

    def rnd():
        return unit([rng.gauss(0, 1) for _ in range(dim)])

    def noisy(center, norm):
        return unit([c + rng.gauss(0, norm / math.sqrt(dim)) for c in center])
    # 40 FAQ topics; 10 confusable pairs (cosine about 0.90 between the two centers)
    topics = []
    for i in range(30):
        topics.append(rnd())
    for i in range(5):
        base = rnd()
        topics.append(base)
        topics.append(unit([b + 0.5 * x for b, x in zip(base, rnd())]))
    templates = [rnd() for _ in range(6)]
    entity_vec = {}
    queries = []
    for i in range(1200):
        if rng.random() < 0.6:
            t = rng.randrange(len(topics))
            queries.append((noisy(topics[t], 0.18), ("faq", t)))
        else:
            tpl = rng.randrange(len(templates))
            ent = rng.randrange(300)
            if ent not in entity_vec:
                entity_vec[ent] = rnd()
            center = unit([a + 0.25 * b for a, b in zip(templates[tpl], entity_vec[ent])])
            queries.append((noisy(center, 0.18), ("order", tpl, ent)))
    n = len(queries)
    vecs = [q[0] for q in queries]
    sim = [[0.0] * i for i in range(n)]
    for i in range(n):
        vi = vecs[i]
        row = sim[i]
        for j in range(i):
            row[j] = sum(map(operator.mul, vi, vecs[j]))
    c_call = call_cost("large", 3500, out=300)
    faq_share = sum(1 for q in queries if q[1][0] == "faq") / n
    print(f"{n} queries: {faq_share*100:.0f}% FAQ (answer depends only on the topic; 5 pairs of topics are confusable, centre cosine about 0.9) and "
          f"{(1-faq_share)*100:.0f}% personalised\n(same template, a different order id: the answer depends on the entity, but the embedding barely moves).")
    print("A hit is WRONG if the returned answer belongs to a different topic / entity.  Cost of one model call: "
          f"${c_call:.4f} (ASSUMED).\n")
    def run(t, faq_only):
        stored = []
        hits = wrong = fh = fw = oh = ow = 0
        for i in range(n):
            if faq_only and queries[i][1][0] != "faq":
                continue
            best, bj = -1.0, -1
            for j in stored:
                sv = sim[i][j] if j < i else sim[j][i]
                if sv > best:
                    best, bj = sv, j
            if best >= t:
                hits += 1
                same = queries[bj][1] == queries[i][1]
                if queries[i][1][0] == "faq":
                    fh += 1; fw += not same
                else:
                    oh += 1; ow += not same
                wrong += not same
            else:
                stored.append(i)
        return hits, wrong, fh, fw, oh, ow
    fr = lambda a, b: f"{a}/{b} ({a/b*100:.0f}%)" if b else "-"
    print(f"  A. one cache for everything")
    print(f"  {'threshold':>10}{'hit rate':>10}{'wrong hits':>12}{'wrong / hits':>14}{'FAQ wrong / FAQ hits':>23}{'personalised wrong / hits':>27}")
    for t in (0.80, 0.88, 0.92, 0.95, 0.97, 0.99):
        hits, wrong, fh, fw, oh, ow = run(t, False)
        print(f"  {t:>10.2f}{hits/n*100:>9.0f}%{wrong:>12}{(wrong/hits*100 if hits else 0):>13.0f}%{fr(fw, fh):>23}{fr(ow, oh):>27}")
    print(f"\n  B. scoped: only FAQ intents use the cache; personalised queries always call the model")
    print(f"  {'threshold':>10}{'hit rate (all traffic)':>24}{'wrong hits':>12}{'saved per 1,000 requests':>26}")
    for t in (0.88, 0.92, 0.95):
        hits, wrong, fh, fw, oh, ow = run(t, True)
        print(f"  {t:>10.2f}{hits/n*100:>23.0f}%{wrong:>12}{'$' + format(hits/n*1000*c_call, '.2f'):>26}")
    print("  Reading: with one cache for everything, a threshold loose enough for a useful hit rate returns wrong answers - worst for personalised questions, where two "
          "different customers' queries look almost identical;\n  strict thresholds avoid the errors and the savings.  Scoping the cache to context-free FAQ intents "
          "removed the wrong hits in THIS geometry; confusable topics still need a margin (the 0.80 row shows it).\n  Key on (tenant, locale, prompt version, data version); "
          "give personalised queries an exact-match cache or none.  Real embedding models have their own geometry: measure on your logs.")


# --------------------------------------------------------------------------
# PART 7 — Cost per successful task: a lever waterfall
# --------------------------------------------------------------------------


def part7():
    hr("PART 7 — Token optimisation: cost per RESOLVED task (all levers ASSUMED; costs computed from Part 4/5 models)")
    H = 0.50        # ASSUMED cost of handling one failed task by a human
    P_total, P_tools = 3000, 2000

    def per_request(model="large", prefix_tools=P_tools, history_scale=1.0, out_scale=1.0, cache=False, batch_share=0.0):
        prefix = P_total - P_tools + prefix_tools
        cost = 0.0
        for k, (var, out) in enumerate(PROFILE):
            fresh = USER_TOKENS + int(var * history_scale)
            o = int(out * out_scale)
            if cache:
                # steady traffic: the first call of a request refreshes the cache, so all calls are hits (assume 95% hit share)
                c = 0.95 * call_cost(model, fresh, cached=prefix, out=o) + 0.05 * call_cost(model, fresh, written=prefix, out=o)
            else:
                c = call_cost(model, fresh + prefix, out=o)
            cost += c
        return cost * (1 - batch_share) + cost * batch_share * BATCH

    q0 = 0.90
    steps = []
    base = per_request()
    steps.append(("baseline: large model, no cache", base, q0))
    c1 = per_request(cache=True)
    steps.append(("+ prompt caching (static prefix)", c1, q0))
    c2 = per_request(cache=True, prefix_tools=600)
    steps.append(("+ tool search: 600 of 2,000 tool tokens (-0.5 pt)", c2, q0 - 0.005))
    c3 = per_request(cache=True, prefix_tools=600, history_scale=0.65)
    steps.append(("+ trim history by 35% (-1.0 pt)", c3, q0 - 0.015))
    c4 = per_request(cache=True, prefix_tools=600, history_scale=0.65, out_scale=0.7)
    steps.append(("+ cap and structure outputs, -30% (-0.5 pt)", c4, q0 - 0.020))
    # routing: cascade from part 5 numbers (recompute compactly): 70% small accepted, 30% to large, quality loss 2 pts vs large (ASSUMED)
    share_large = 0.35
    c_small_req = per_request("small", cache=True, prefix_tools=600, history_scale=0.65, out_scale=0.7)
    c5 = c_small_req * 1.15 + share_large * c4      # small + verifier overhead (15% of a small call) + escalations
    steps.append(("+ cascade: 35% escalate to large (-2.0 pt)", c5, q0 - 0.040))
    c6 = c5 * (1 - 0.2 * (1 - BATCH))
    steps.append(("+ batch the 20% non-urgent traffic (x0.5 on 20%)", c6, q0 - 0.040))
    print(f"ASSUMED: a failed task costs H dollars to handle (human, refund, churn).  Quality effects of each lever are my assumptions (shown); model costs are computed.")
    print(f"  {'step':<54}{'model $/1k':>11}{'success':>9}{'$/1k successes':>16}{'all-in H=$0.05':>16}{'all-in H=$0.50':>16}")
    for name, c, q in steps:
        print(f"  {name:<54}{c*1000:>11.2f}{q*100:>8.1f}%{c/q*1000:>16.2f}{(c + (1-q)*0.05)*1000:>16.2f}{(c + (1-q)*H)*1000:>16.2f}")
    print("\nBreak-even cost of a failure for each lever: it pays only if H < (cost saved per task) / (quality lost).")
    for (n0, c0, q0_), (n1, c1_, q1_) in zip(steps, steps[1:]):
        dq = q0_ - q1_
        dc = c0 - c1_
        if dq > 0:
            print(f"  {n1:<54} saves ${dc*1000:>5.2f}/1k, loses {dq*100:.1f} pt -> pays only if H < ${dc/dq:.2f}")
        else:
            print(f"  {n1:<54} saves ${dc*1000:>5.2f}/1k, loses no quality -> always pays")
    aggressive = per_request(cache=True, prefix_tools=300, history_scale=0.25, out_scale=0.4)
    print("\nAn aggressive lever on top of baseline + caching (drop most history and tools, force very short outputs): cost falls, quality falls more.")
    print(f"  {'step':<54}{'model $/1k':>11}{'success':>9}{'$/1k successes':>16}{'all-in H=$0.05':>16}{'all-in H=$0.50':>16}")
    for name, c, q in [("baseline + caching", c1, q0), ("aggressive compression (-8 pt ASSUMED)", aggressive, q0 - 0.08)]:
        print(f"  {name:<54}{c*1000:>11.2f}{q*100:>8.1f}%{c/q*1000:>16.2f}{(c + (1-q)*0.05)*1000:>16.2f}{(c + (1-q)*H)*1000:>16.2f}")
    print("  -> judge a lever by the cost of a RESOLVED task including what failures cost you, not by tokens saved: the same lever "
          "is a win or a loss depending on H.")


# --------------------------------------------------------------------------
# PART 8 — A real local model: load time, prefill, generation
# --------------------------------------------------------------------------


class OllamaModel:
    def __init__(self, model, host="http://localhost:11434"):
        self.model, self.host = model, host

    def _post(self, path, payload):
        req = urllib.request.Request(self.host + path, json.dumps(payload).encode(), {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=600) as r:
            return json.loads(r.read())

    def chat(self, messages, keep_alive=None, max_tokens=64):
        payload = {"model": self.model, "messages": messages, "stream": False,
                   "options": {"temperature": 0, "seed": 1, "num_predict": max_tokens}}
        if keep_alive is not None:
            payload["keep_alive"] = keep_alive
        return self._post("/api/chat", payload)


LONG_SYSTEM = ("You are a support agent for an online shop. " + "Policy: refunds above 100 euros need a human; always cite the policy section. " * 60)
QUESTIONS = ["Where is order 1042?", "Can I return a jacket after 20 days?", "How do I change my delivery address?"]


def ms(ns):
    return ns / 1e6


def part8(models, host, post=None):
    hr("PART 8 — A REAL local model through Ollama: load time, prompt processing, generation")
    for model in models:
        om = OllamaModel(model, host)
        if post is not None:
            om._post = post
        print(f"\nModel: {model}")
        rows = []
        try:
            for i, q in enumerate(QUESTIONS * 2):
                t0 = time.perf_counter()
                out = om.chat([{"role": "system", "content": LONG_SYSTEM}, {"role": "user", "content": q}])
                wall = time.perf_counter() - t0
                rows.append((i + 1, q[:30], wall, out))
        except (urllib.error.URLError, OSError) as e:
            print(f"  could not reach Ollama at {host}: {e}")
            continue
        print(f"  {'call':>4} {'question':<31}{'wall s':>7}{'load ms':>9}{'prompt tok':>11}{'prompt ms':>10}{'gen tok':>8}{'gen ms':>8}{'tok/s':>7}")
        for i, q, wall, o in rows:
            ev = o.get("eval_duration", 0)
            tps = o.get("eval_count", 0) / (ev / 1e9) if ev else 0
            print(f"  {i:>4} {q:<31}{wall:>7.2f}{ms(o.get('load_duration', 0)):>9.0f}{o.get('prompt_eval_count', 0):>11}"
                  f"{ms(o.get('prompt_eval_duration', 0)):>10.0f}{o.get('eval_count', 0):>8}{ms(ev):>8.0f}{tps:>7.1f}")
        print("  The same long system prompt is sent on every call.  Compare 'load ms' on the first and later calls, and 'prompt tok' / 'prompt ms'"
              " across calls:\n  whether your server reuses the shared prefix is something to OBSERVE here, not to assume.")


def list_models(host):
    try:
        with urllib.request.urlopen(host + "/api/tags", timeout=5) as r:
            return [m["name"] for m in json.loads(r.read()).get("models", [])]
    except (urllib.error.URLError, OSError):
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-llm", action="store_true")
    ap.add_argument("--models", default="")
    ap.add_argument("--host", default="http://localhost:11434")
    ap.add_argument("--parts", default="1,2,3,4,5,6,7,8")
    a = ap.parse_args()
    parts = {int(x) for x in a.parts.split(",")}
    for n, fn in [(1, part1), (2, part2), (3, part3), (4, part4), (5, part5), (6, part6), (7, part7)]:
        if n in parts:
            fn()
    if 8 in parts and not a.no_llm:
        models = [m for m in a.models.split(",") if m]
        if not models:
            avail = list_models(a.host)
            if avail is None:
                print("\nPart 8 skipped: Ollama is not reachable at", a.host)
                return
            models = avail[:1]
        part8(models, a.host)
    print("\nDone.")


if __name__ == "__main__":
    main()
