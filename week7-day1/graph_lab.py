#!/usr/bin/env python3
"""
Lab W7-D1: LangGraph fundamentals — state, nodes, edges, reducers, checkpoints, interrupts and stores, built from scratch
=======================================================================================================================

OBJECTIVE
---------
LangGraph models an agent workflow as a GRAPH: a shared STATE, NODES (functions that read the state and return updates), EDGES (what runs next, possibly chosen
by a router function), and a CHECKPOINTER that saves the state after every step so a run can pause, resume, be inspected and be replayed. This lab builds a
tiny engine (about 200 lines, standard library only) with the same concepts, so you can see every mechanism, and then re-builds the patterns of Week 6 on it.

  Part 1  State and reducers       what happens when two nodes write the same key; the lost-update bug and how reducers fix it
  Part 2  Nodes, edges, steps      a refund workflow with parallel lookups, a join, a conditional edge; graph validation; a drawn diagram
  Part 3  The agent loop as graph  model node <-> tools node, a routing edge, recursion limits, and a loop guard as graph structure (Lesson 29)
  Part 4  Plan / execute / replan  the Day 5 pattern as a graph with a bounded replan loop
  Part 5  Checkpoints and threads  resume after a crash, at-least-once replays and idempotency, isolated threads, time travel, version mismatch
  Part 6  Human in the loop        interrupt(), pause, resume in a NEW process-like object, and the 'code before interrupt runs twice' pitfall
  Part 7  Thread state vs. store   thread-scoped state versus cross-thread memory (Lesson 30)
  Part 8  (optional) real LangGraph  the same small graph on the real library if it is installed

WHAT YOU SHOULD LEARN
---------------------
* A graph is a way to make control flow explicit: nodes do work, edges decide order, state carries data, reducers decide how concurrent updates combine.
* Loops, limits, approvals and durable resume are properties of the graph and checkpointer, not ad-hoc code scattered through an agent.
* Checkpoints give AT-LEAST-ONCE execution of nodes: a node can run again after a crash, so nodes with side effects must be idempotent (Lesson 29).
* An interrupt re-runs its node from the top when resumed: put side effects after it, or make them idempotent.
* Thread state is per conversation; long-term memory is a separate store keyed by user (Lesson 30).

HONESTY NOTE
------------
Parts 1-7 run on MY mini engine, which models LangGraph's concepts (super-steps, reducers, conditional edges, checkpoints per thread, interrupt and resume, a
key-value store). It is NOT LangGraph and simplifies it: interrupts and failures are supported only in single-node steps; there is no streaming of tokens, no
subgraphs, no Send/Command, no async. Behaviours I claim for the real library: 'recursion_limit counts super-steps', 'the default limit is about 10,000' and 'a resumed node restarts from its
beginning' I checked against search results quoting the current LangChain/LangGraph documentation; 'concurrent writes to a key without a reducer raise an
InvalidUpdateError' I found only in third-party sources; the rest is from memory. None was checked against the installed library (it was not installed where I
built this, and the sandbox could not reach PyPI). Part 8 runs the real library if you install it; I could not test Part 8 at all, so treat its first
run as the test and read the current documentation when a name differs. The 'models' are scripted stand-ins, not LLMs.

USAGE
-----
    python3 graph_lab.py
    # optional Part 8:  python3 -m venv .venv && . .venv/bin/activate && pip install langgraph && python3 graph_lab.py
"""

import copy
import json
import os
import re
import shutil
import tempfile

START, END = "__start__", "__end__"


def banner(t):
    print("\n" + "=" * 118 + f"\n{t}\n" + "=" * 118)


def clip(s, n=96):
    s = str(s).replace("\n", " ")
    return s if len(s) <= n else s[: n - 3] + "..."


# ======================================================================================================================
# THE MINI ENGINE
# ======================================================================================================================
class GraphError(Exception):
    pass


class InvalidUpdateError(GraphError):
    pass


class GraphRecursionError(GraphError):
    pass


class Interrupt(Exception):
    def __init__(self, payload):
        super().__init__("interrupt")
        self.payload = payload


_NO = object()
_CTX = {"has_resume": False, "value": None}


def interrupt(payload):
    """Pause the run here and ask the outside world. On resume the node restarts from its first line and this call returns the resume value."""
    if _CTX["has_resume"]:
        _CTX["has_resume"] = False
        return _CTX["value"]
    raise Interrupt(payload)


class MemoryCheckpointer:
    def __init__(self):
        self.data = {}

    def history(self, thread):
        return copy.deepcopy(self.data.get(thread, []))

    def set_history(self, thread, hist):
        self.data[thread] = copy.deepcopy(hist)

    def append(self, thread, cp):
        self.data.setdefault(thread, []).append(copy.deepcopy(cp))


class FileCheckpointer(MemoryCheckpointer):
    """Same interface, but every checkpoint is a JSON file on disk: another object (or process) can resume the thread."""

    def __init__(self, folder):
        self.folder = folder

    def _path(self, thread):
        return os.path.join(self.folder, f"{thread}.json")

    def history(self, thread):
        p = self._path(thread)
        return json.load(open(p)) if os.path.exists(p) else []

    def set_history(self, thread, hist):
        json.dump(hist, open(self._path(thread), "w"))

    def append(self, thread, cp):
        self.set_history(thread, self.history(thread) + [cp])


class Graph:
    def __init__(self, schema):
        """schema: {key: (reducer or None, default)}. reducer(old, new) combines concurrent or successive writes; None = overwrite, one writer per step."""
        self.schema, self.nodes, self.edges, self.joins, self.cond = schema, {}, [], [], {}

    def add_node(self, name, fn):
        self.nodes[name] = fn
        return self

    def add_edge(self, src, dst):
        if isinstance(src, (list, tuple)):
            self.joins.append((tuple(src), dst))     # a join: dst runs only after ALL sources have run
        else:
            self.edges.append((src, dst))
        return self

    def add_conditional_edges(self, src, router, targets):
        self.cond[src] = (router, tuple(targets))    # router(state) -> a target name (or a list of names)
        return self

    def _out(self, n):
        return [d for s, d in self.edges if s == n] + [d for s, (r, ts) in self.cond.items() if s == n for d in ts] + [d for ss, d in self.joins if n in ss]

    def validate(self):
        probs, known = [], set(self.nodes) | {START, END}
        for s, d in self.edges + [(x, d) for ss, d in self.joins for x in ss] + [(s, d) for s, (r, ts) in self.cond.items() for d in ts]:
            for n in (s, d):
                if n not in known:
                    probs.append(f"edge uses unknown node '{n}'")
        if not [1 for s, _ in self.edges if s == START]:
            probs.append("no edge leaves START")
        seen, todo = set(), [START]
        while todo:
            n = todo.pop()
            if n not in seen:
                seen.add(n)
                todo += [d for d in self._out(n) if d in known]
        probs += [f"node '{n}' is unreachable from START" for n in sorted(set(self.nodes) - seen)]
        for n in sorted(self.nodes):
            reach, todo = set(), [n]
            while todo:
                x = todo.pop()
                if x not in reach:
                    reach.add(x)
                    todo += [d for d in self._out(x) if d in known]
            if END not in reach:
                probs.append(f"node '{n}' has no path to END (a run that enters it can never finish)")
        return sorted(set(probs))

    def compile(self, checkpointer=None):
        probs = self.validate()
        if probs:
            raise GraphError("; ".join(probs))
        return App(self, checkpointer)

    def mermaid(self):
        lines = ["graph TD"]
        lines += [f"  {s} --> {d}" for s, d in self.edges]
        lines += [f"  {x} --> {d}" for ss, d in self.joins for x in ss]
        lines += [f"  {s} -.-> {d}" for s, (r, ts) in self.cond.items() for d in ts]
        return "\n".join(lines)


class App:
    def __init__(self, g, cp):
        self.g, self.cp = g, cp

    def _defaults(self):
        return {k: copy.deepcopy(d) for k, (r, d) in self.g.schema.items()}

    def _apply(self, state, writes):
        """writes: {node: update}. Combine with reducers; two writers to a key without a reducer is an error (as in LangGraph, from memory)."""
        state, by_key = dict(state), {}
        for node, upd in writes.items():
            for k, v in upd.items():
                if k not in self.g.schema:
                    raise GraphError(f"node '{node}' wrote unknown state key '{k}' (schema: {sorted(self.g.schema)})")
                by_key.setdefault(k, []).append((node, v))
        for k, items in by_key.items():
            red = self.g.schema[k][0]
            if red is None:
                if len(items) > 1:
                    raise InvalidUpdateError(f"key '{k}' received {len(items)} values in one step from {[n for n, _ in items]} and has no reducer")
                state[k] = items[0][1]
            else:
                for _, v in items:
                    state[k] = red(state[k], v)
        return state

    def _next(self, ran, state, joined):
        nxt = set()
        for src in ran:
            nxt |= {d for s, d in self.g.edges if s == src}
            if src in self.g.cond:
                router, targets = self.g.cond[src]
                r = router(copy.deepcopy(state))
                for d in ([r] if isinstance(r, str) else list(r)):
                    if d not in targets:
                        raise GraphError(f"router of '{src}' returned '{d}', which is not one of its declared targets {list(targets)}")
                    nxt.add(d)
        for srcs, d in self.g.joins:
            joined[d] = sorted(set(joined.get(d, [])) | (set(srcs) & set(ran)))
            if set(joined[d]) >= set(srcs):
                nxt.add(d)
                joined[d] = []
        return sorted(nxt - {END}), joined

    def get_state(self, thread):
        h = self.cp.history(thread) if self.cp else []
        return {"values": h[-1]["state"], "next": h[-1]["next"], "step": h[-1]["step"]} if h else None

    def history(self, thread):
        return self.cp.history(thread) if self.cp else []

    def fork(self, thread, step, new_thread, update=None):
        """Time travel: copy the history of `thread` up to checkpoint `step` into `new_thread`, optionally editing the state there."""
        h = self.cp.history(thread)[: step + 1]
        if update:
            last = h[-1]
            h.append({"step": last["step"] + 1, "state": self._apply(last["state"], {"update_state": update}), "next": last["next"], "joined": last["joined"], "ran": ["(edited)"]})
        self.cp.set_history(new_thread, h)
        return new_thread

    def stream(self, input=None, thread="t1", limit=25, resume=_NO):
        h = self.cp.history(thread) if self.cp else []
        if resume is not _NO or (input is None and h):
            if not h or not h[-1]["next"]:
                raise GraphError(f"thread '{thread}' has nothing to resume")
            state, todo, joined = copy.deepcopy(h[-1]["state"]), list(h[-1]["next"]), dict(h[-1]["joined"])
            missing = [n for n in todo if n not in self.g.nodes]
            if missing:
                raise GraphError(f"checkpoint on thread '{thread}' wants to run {missing}, which this version of the graph does not have")
            if resume is not _NO:
                _CTX.update(has_resume=True, value=resume)
        else:
            state = self._apply(copy.deepcopy(h[-1]["state"]) if h else self._defaults(), {"input": input or {}})
            todo, joined = sorted(d for s, d in self.g.edges if s == START), {}
            if self.cp:
                self.cp.append(thread, {"step": len(h), "state": state, "next": todo, "joined": joined, "ran": ["(input)"]})
        n = 0
        while todo:
            if n >= limit:
                raise GraphRecursionError(f"recursion limit {limit} reached (super-steps) with {todo} still to run")
            n += 1
            snapshot, writes = copy.deepcopy(state), {}
            for name in todo:                                   # every node of a step sees the SAME snapshot (parallel semantics)
                try:
                    writes[name] = self.g.nodes[name](copy.deepcopy(snapshot)) or {}
                except Interrupt as it:
                    if len(todo) > 1:
                        raise GraphError("mini engine: interrupts are supported only in single-node steps")
                    _CTX["has_resume"] = False
                    yield ("interrupt", it.payload)
                    return
            state = self._apply(state, writes)
            ran, (todo, joined) = todo, self._next(todo, state, joined)
            if self.cp:
                self.cp.append(thread, {"step": len(self.cp.history(thread)), "state": state, "next": todo, "joined": joined, "ran": ran})
            yield ("update", {k: v for k, v in writes.items()})
        yield ("done", state)

    def invoke(self, input=None, thread="t1", limit=25, resume=_NO):
        last = None
        for kind, payload in self.stream(input, thread, limit, resume):
            if kind == "interrupt":
                return dict(self.get_state(thread)["values"], __interrupt__=payload)
            last = payload
        return last


# ======================================================================================================================
# A small world and tools (shared by Parts 2-7)
# ======================================================================================================================
def new_world(**flags):
    w = {"orders": {1042: {"customer_id": "C7", "total": 89.0}, 1043: {"customer_id": "C8", "total": 240.0}},
         "customers": {"C7": {"email": "ana@example.com", "merged_into": None}, "C8": {"email": "bo@example.com", "merged_into": None}, "C9": {"email": "ana@example.com", "merged_into": None}},
         "policy": {"late delivery": {"refund_pct": 1.0}}, "ledger": [], "outbox": [], "idem": {}, "outage": False, "crash_after_refund": False, "audit": 0}
    w.update(flags)
    return w


def call_tool(name, a, w):
    if name == "get_order":
        o = w["orders"].get(a["order_id"])
        return (True, dict(o, order_id=a["order_id"])) if o else (False, f"not_found: order {a['order_id']}")
    if name == "get_customer":
        c = w["customers"].get(a["customer_id"])
        if not c:
            return False, f"not_found: customer {a['customer_id']}"
        if c["merged_into"]:
            return False, f"customer {a['customer_id']} was merged into {c['merged_into']}; use customer_id {c['merged_into']}"
        return True, {"customer_id": a["customer_id"], "email": c["email"]}
    if name == "get_policy":
        return True, w["policy"][a["topic"]]
    if name == "calc":
        return True, {"value": round(a["a"] * a["b"], 2)}
    if name == "issue_refund":
        key = a.get("idempotency_key")
        if key and key in w["idem"]:
            return True, w["idem"][key]
        w["ledger"].append((a["order_id"], a["amount"]))
        res = {"refund_id": f"R{len(w['ledger']):03d}"}
        if key:
            w["idem"][key] = res
        if w["crash_after_refund"]:
            w["crash_after_refund"] = False
            raise ConnectionError("connection dropped after the refund was applied (reply lost)")
        return True, res
    if name == "send_email":
        if w["outage"]:
            raise ConnectionError("mail service unavailable")
        w["outbox"].append((a["to"], a["body"]))
        return True, {"sent": True}
    return False, f"unknown_tool: {name}"


def add_lists(a, b):
    return a + b


# ======================================================================================================================
# PART 1 — State and reducers
# ======================================================================================================================
def part1():
    banner("PART 1 — State and reducers: what happens when two nodes write the same key in the same step?")
    cases = [("no reducer (overwrite)", None, 0, "from a", "from b"), ("append to a list", add_lists, [], ["a"], ["b"]),
             ("add numbers", lambda x, y: x + y, 0, 1, 2), ("merge dicts", lambda x, y: {**x, **y}, {}, {"a": 1}, {"b": 2}), ("keep the maximum", max, 0, 3, 7)]
    print(f"{'reducer for key x':<26}{'node a writes':<16}{'node b writes':<16}result of the step")
    for name, red, default, va, vb in cases:
        g = Graph({"x": (red, default)})
        g.add_node("a", lambda s, v=va: {"x": v}).add_node("b", lambda s, v=vb: {"x": v})
        g.add_edge(START, "a").add_edge(START, "b").add_edge("a", END).add_edge("b", END)
        try:
            res = f"x = {g.compile().invoke({})['x']}"
        except GraphError as e:
            res = f"{type(e).__name__}: {clip(e, 70)}"
        print(f"{name:<26}{str(va):<16}{str(vb):<16}{res}")
    print("\nThe classic lost update: two parallel nodes each count one item. Naive 'read, add one, write back' versus a reducer:")
    naive = {"count": 0}
    snap = dict(naive)
    for _ in range(2):
        naive.update({"count": snap["count"] + 1})            # both nodes read the SAME snapshot, then the last write wins
    g = Graph({"count": (lambda x, y: x + y, 0)})
    g.add_node("a", lambda s: {"count": 1}).add_node("b", lambda s: {"count": 1}).add_edge(START, "a").add_edge(START, "b").add_edge("a", END).add_edge("b", END)
    print(f"   naive merge (state.update with count+1 from a snapshot): count = {naive['count']}   <- one increment lost")
    print(f"   reducer 'add' with each node returning +1:                  count = {g.compile().invoke({})['count']}")
    print("\nReading: nodes do not mutate shared state; each returns an UPDATE, and the engine combines the updates of a step using one rule per key (a reducer). Without a reducer, two writers in")
    print("one step is an error rather than a silent last-write-wins (as I remember LangGraph's behaviour). Choose the reducer from the meaning of the key: messages and logs append, counters add,")
    print("sets and maps merge, 'latest value' keys must have a single writer. A reducer must be commutative enough for the order of parallel nodes not to matter, or you will get flaky results.")


# ======================================================================================================================
# PART 2 — Nodes, edges, super-steps: a refund workflow
# ======================================================================================================================
REFUND_SCHEMA = {"order_id": (None, 0), "order": (None, None), "policy": (None, None), "amount": (None, None), "approved": (None, None),
                 "status": (None, "new"), "log": (add_lists, [])}


def build_refund_graph(w, idempotent=True, approval=False, notify_name="notify", effect_before_interrupt=False):
    def get_order(s):
        ok, d = call_tool("get_order", {"order_id": s["order_id"]}, w)
        return {"order": d, "log": ["get_order"]}

    def get_policy(s):
        return {"policy": call_tool("get_policy", {"topic": "late delivery"}, w)[1], "log": ["get_policy"]}

    def decide(s):
        return {"amount": round(s["order"]["total"] * s["policy"]["refund_pct"], 2), "log": ["decide"]}

    def refund(s):
        args = {"order_id": s["order_id"], "amount": s["amount"]}
        if idempotent:
            args["idempotency_key"] = f"refund-{s['order_id']}"
        call_tool("issue_refund", args, w)
        return {"status": "refunded", "log": ["refund"]}

    def notify(s):
        call_tool("send_email", {"to": w["customers"][w["orders"][s["order_id"]]["customer_id"]]["email"], "body": f"Refunded {s['amount']}"}, w)
        return {"status": "done", "log": [notify_name]}

    def escalate(s):
        return {"status": "escalated: a human must approve amounts over $100", "log": ["escalate"]}

    def approve(s):
        if effect_before_interrupt:
            w["audit"] += 1                                    # a side effect BEFORE the interrupt: runs again when the node restarts on resume
        ok = interrupt({"question": f"Approve refund of ${s['amount']} for order {s['order_id']}?", "amount": s["amount"]})
        if not effect_before_interrupt:
            w["audit"] += 1                                    # after the interrupt: runs once
        return {"approved": bool(ok), "log": ["approve"], "status": "approved" if ok else "rejected by human"}

    g = Graph(REFUND_SCHEMA)
    g.add_node("get_order", get_order).add_node("get_policy", get_policy).add_node("decide", decide).add_node("refund", refund).add_node(notify_name, notify)
    g.add_node("approve" if approval else "escalate", approve if approval else escalate)
    g.add_edge(START, "get_order").add_edge(START, "get_policy").add_edge(["get_order", "get_policy"], "decide")
    gate = "approve" if approval else "escalate"
    g.add_conditional_edges("decide", lambda s: "refund" if s["amount"] <= 100 else gate, ["refund", gate])
    if approval:
        g.add_conditional_edges("approve", lambda s: "refund" if s["approved"] else END, ["refund", END])
    else:
        g.add_edge("escalate", END)
    g.add_edge("refund", notify_name).add_edge(notify_name, END)
    return g


def part2():
    banner("PART 2 — Nodes, edges and super-steps: a refund workflow with parallel lookups, a join and a conditional edge")
    print("Validation happens when the graph is compiled, before anything runs. Four broken graphs:\n")
    bad = []
    g = Graph({"x": (None, 0)}); g.add_node("a", lambda s: {}).add_edge(START, "a").add_edge("a", "ghost"); bad.append(("edge to a node that does not exist", g))
    g = Graph({"x": (None, 0)}); g.add_node("a", lambda s: {}).add_node("orphan", lambda s: {}).add_edge(START, "a").add_edge("a", END).add_edge("orphan", END); bad.append(("a node nobody can reach", g))
    g = Graph({"x": (None, 0)}); g.add_node("a", lambda s: {}).add_node("b", lambda s: {}).add_edge(START, "a").add_edge("a", "b").add_edge("b", "a"); bad.append(("a loop with no way out", g))
    g = Graph({"x": (None, 0)}); g.add_node("a", lambda s: {"y": 1}).add_edge(START, "a").add_edge("a", END); bad.append(("a node that writes a key not in the schema (found at run time)", g))
    for name, g in bad:
        try:
            g.compile().invoke({})
            res = "compiled and ran (!)"
        except GraphError as e:
            res = clip(e, 80)
        print(f"   {name:<66}{res}")
    w = new_world()
    app = build_refund_graph(w).compile()
    print("\nThe workflow, as Mermaid text (paste into any Mermaid viewer; solid = fixed edge, dotted = a router chooses among them):\n")
    print("   " + app.g.mermaid().replace("\n", "\n   "))
    for oid in (1042, 1043):
        w = new_world()
        app = build_refund_graph(w).compile()
        print(f"\nRun for order {oid} (total {w['orders'][oid]['total']}); every line is one SUPER-STEP: the nodes in it run 'together' on the same snapshot of the state:")
        n = 0
        for kind, payload in app.stream({"order_id": oid}):
            if kind == "update":
                n += 1
                print(f"   step {n}: " + "   ".join(f"{node} -> {clip({k: v for k, v in upd.items() if k != 'log'}, 52)}" for node, upd in payload.items()))
            elif kind == "done":
                print(f"   final: status = {payload['status']!r}; log = {payload['log']}")
        print(f"   effects: refunds {w['ledger'] or 'none'}, emails {w['outbox'] or 'none'}")
    print("\nReading: the lookups run in the SAME step (they do not depend on each other), 'decide' waits for both (a join), and a router sends small refunds to the refund node and large ones to a")
    print("human-gate node. Everything a reviewer wants to know about the control flow is in the edges; everything the nodes share is in the state. The same run in plain Python would hide the order")
    print("and the branches inside function calls. That visibility, plus the checkpoints in Part 5, is what the graph buys you; it costs you a schema, reducers and a framework to learn.")


# ======================================================================================================================
# PART 3 — The agent loop of Lesson 29 as a graph
# ======================================================================================================================
AGENT_SCHEMA = {"messages": (add_lists, []), "status": (None, "running")}


def sensible_model(s):
    done = [m["name"] for m in s["messages"] if m["role"] == "tool"]
    plan = [("get_order", {"order_id": 1042}), ("issue_refund", {"order_id": 1042, "amount": 89.0, "idempotency_key": "refund-1042"}),
            ("send_email", {"to": "ana@example.com", "body": "Refunded 89.0"})]
    if len(done) < len(plan):
        n, a = plan[len(done)]
        return {"messages": [{"role": "assistant", "tool_calls": [{"name": n, "args": a}]}]}
    return {"messages": [{"role": "assistant", "content": "Order 1042 refunded 89.0 and the customer was emailed."}]}


def stuck_model(s):
    return {"messages": [{"role": "assistant", "tool_calls": [{"name": "get_order", "args": {"order_id": 1042}}]}]}


def build_agent_graph(model, w, repeat_guard=0):
    def tools(s):
        out = []
        for c in s["messages"][-1]["tool_calls"]:
            ok, d = call_tool(c["name"], c["args"], w)
            out.append({"role": "tool", "name": c["name"], "content": json.dumps(d) if ok else str(d)})
        return {"messages": out}

    def give_up(s):
        return {"status": f"stopped by guard: the same call was made {repeat_guard} times"}

    def route(s):
        last = s["messages"][-1]
        if not last.get("tool_calls"):
            return END
        if repeat_guard:
            calls = [json.dumps(c, sort_keys=True) for m in s["messages"] if m["role"] == "assistant" for c in m.get("tool_calls", [])]
            if calls.count(calls[-1]) >= repeat_guard:
                return "give_up"
        return "tools"
    g = Graph(AGENT_SCHEMA)
    g.add_node("model", model).add_node("tools", tools).add_node("give_up", give_up)
    g.add_edge(START, "model").add_conditional_edges("model", route, ["tools", "give_up", END]).add_edge("tools", "model").add_edge("give_up", END)
    return g


def part3():
    banner("PART 3 — The agent loop as a graph: model node, tools node, a routing edge; limits become graph properties")
    print(f"{'model':<10}{'graph configuration':<40}{'outcome':<62}{'super-steps':>12}{'tool calls':>11}")
    for mname, model in (("sensible", sensible_model), ("stuck", stuck_model)):
        for cname, limit, guard in (("recursion limit 25 (my choice)", 25, 0), ("recursion limit 6", 6, 0), ("limit 25 + repeat guard (3)", 25, 3)):
            w = new_world()
            app = build_agent_graph(model, w, guard).compile()
            steps, calls, last = 0, 0, None
            try:
                for kind, payload in app.stream({"messages": [{"role": "user", "content": "Order 1042 arrived late. Refund it and email the customer."}]}, limit=limit):
                    if kind == "update":
                        steps += 1
                        calls += len(payload.get("tools", {}).get("messages", []))
                    last = payload
                out = last["status"] if last["status"] != "running" else "answer: " + clip(last["messages"][-1]["content"], 50)
            except GraphRecursionError as e:
                out = "ERROR " + clip(e, 53)
            print(f"{mname:<10}{cname:<40}{out:<62}{steps:>12}{calls:>11}")
    print("\nReading: the loop of Lesson 29 is a CYCLE (model -> tools -> model) with a conditional edge that exits when the model asks for no tool. The step limit is a property of the run; the repeat")
    print("guard is just another node and edge, so a reviewer sees it in the drawing. Note what the limit counts: SUPER-STEPS, and each tool round trip is two of them (model, then tools), so a limit of 6")
    print("stops even the well-behaved run after its three tool calls, one step before the final answer. Set the limit from the longest legitimate run, not from a round number, and always handle the recursion error (it is a stop reason).")
    print("In the REAL library the default limit is not 25: the current documentation says about 10,000 super-steps (older guides still say 25), so an agent that loops will run a very long time, and cost a lot,")
    print("unless YOU set a limit (the config key is recursion_limit) and add loop guards like the one above.")


# ======================================================================================================================
# PART 4 — Plan / execute / replan as a graph
# ======================================================================================================================
PLAN_SCHEMA = {"plan": (None, None), "idx": (None, 0), "results": (lambda a, b: {**a, **b}, {}), "error": (None, None), "replans": (None, 0), "status": (None, "running"), "log": (add_lists, [])}
REF2 = re.compile(r"\$(\w+)\.(\w+)")


def plan_steps():
    return [{"name": "order", "tool": "get_order", "args": {"order_id": 1042}},
            {"name": "customer", "tool": "get_customer", "args": {"customer_id": "$order.customer_id"}},
            {"name": "policy", "tool": "get_policy", "args": {"topic": "late delivery"}},
            {"name": "amount", "tool": "calc", "args": {"a": "$order.total", "b": "$policy.refund_pct"}},
            {"name": "refund", "tool": "issue_refund", "args": {"order_id": 1042, "amount": "$amount.value", "idempotency_key": "refund-1042"}},
            {"name": "mail", "tool": "send_email", "args": {"to": "$customer.email", "body": "Your refund was issued."}}]


def build_plan_graph(w, max_replans):
    def resolve(v, res):
        if isinstance(v, str) and REF2.fullmatch(v):
            n, f = REF2.fullmatch(v).groups()
            return res[n][f]
        return {k: resolve(x, res) for k, x in v.items()} if isinstance(v, dict) else v

    def plan(s):
        return {"plan": plan_steps(), "idx": 0, "log": ["plan"]}

    def execute(s):
        step = s["plan"][s["idx"]]
        ok, d = call_tool(step["tool"], resolve(step["args"], s["results"]), w)
        if not ok:
            return {"error": f"{step['name']}: {d}", "log": [f"execute:{step['name']} FAILED"]}
        return {"results": {step["name"]: d}, "idx": s["idx"] + 1, "error": None, "log": [f"execute:{step['name']}"]}

    def replan(s):
        m = re.search(r"use customer_id (\w+)", s["error"])
        new = copy.deepcopy(s["plan"])
        for st in new:
            if m and st["tool"] == "get_customer":
                st["args"]["customer_id"] = m.group(1)
        return {"plan": new, "replans": s["replans"] + 1, "error": None, "log": ["replan"]}

    g = Graph(PLAN_SCHEMA)
    g.add_node("plan", plan).add_node("execute", execute).add_node("replan", replan)
    g.add_node("answer", lambda s: {"status": "ok", "log": ["answer"]}).add_node("give_up", lambda s: {"status": f"stopped: {s['error']} (replans used: {s['replans']})", "log": ["give_up"]})

    def after_execute(s):
        if s["error"]:
            return "replan" if s["replans"] < max_replans else "give_up"
        return "answer" if s["idx"] >= len(s["plan"]) else "execute"
    g.add_edge(START, "plan").add_edge("plan", "execute").add_conditional_edges("execute", after_execute, ["execute", "replan", "answer", "give_up"])
    g.add_edge("replan", "execute").add_edge("answer", END).add_edge("give_up", END)
    return g


def part4():
    banner("PART 4 — Plan, execute, replan as a graph (Lesson 30): a bounded loop with a conditional edge")
    print(f"{'world':<10}{'max replans':>12}  {'status':<70}{'super-steps':>12}  refunds / emails")
    for merged in (False, True):
        for mr in (2, 0):
            w = new_world()
            if merged:
                w["customers"]["C7"]["merged_into"] = "C9"
            app = build_plan_graph(w, mr).compile()
            steps, last = 0, None
            for kind, payload in app.stream({}):
                steps += kind == "update"
                last = payload
            print(f"{'surprise' if merged else 'normal':<10}{mr:>12}  {clip(last['status'], 68):<70}{steps:>12}  {len(w['ledger'])} / {len(w['outbox'])}")
            if merged and mr == 2:
                trace = last["log"]
    print(f"\nNode sequence of the surprise run with replanning allowed:\n   {' -> '.join(trace)}")
    print("\nReading: planning, executing and replanning are three nodes; the decision 'continue, replan, answer or give up' is ONE router function that you can unit-test. The replan bound is a")
    print("number in that router, and the 'give_up' node produces a typed stop reason. Compare with Day 5, where the same logic lived in a Python function: here the loop is visible in the graph,")
    print("and (Part 5) every step is checkpointed, so a crash in the middle of the plan does not restart the whole task.")


# ======================================================================================================================
# PART 5 — Checkpoints and threads
# ======================================================================================================================
def run_until_failure(app, thread, init):
    try:
        app.invoke(init, thread=thread)
        return "completed"
    except ConnectionError as e:
        return f"FAILED: {e}"


def part5():
    banner("PART 5 — Checkpoints and threads: resume, at-least-once replays, isolation, time travel, version mismatch")
    tmp = tempfile.mkdtemp(prefix="graphlab_")
    try:
        print("5a. The mail service is down when the last node runs. The refund node is NOT idempotent here (no key).")
        w = new_world(outage=True)
        app = build_refund_graph(w, idempotent=False).compile(FileCheckpointer(tmp))
        print(f"   run 1: {run_until_failure(app, 'a', {'order_id': 1042})};  refunds so far: {len(w['ledger'])}")
        print(f"   checkpoint says the next node is {app.get_state('a')['next']} (state saved after step {app.get_state('a')['step']})")
        w["outage"] = False
        app.invoke(None, thread="a")
        print(f"   WITH checkpoints: the service is back; resume the thread -> refunds {len(w['ledger'])}, emails {len(w['outbox'])}   (only the failed node ran again)")
        w2 = new_world(outage=True)
        app2 = build_refund_graph(w2, idempotent=False).compile()
        print(f"   WITHOUT checkpoints: run 1: {run_until_failure(app2, 'x', {'order_id': 1042})}")
        w2["outage"] = False
        app2.invoke({"order_id": 1042}, thread="x")
        print(f"   an operator re-runs the whole graph -> refunds {len(w2['ledger'])}, emails {len(w2['outbox'])}   <- the customer was refunded twice")

        print("\n5b. A crash INSIDE the refund node, after the money moved but before the node returned (reply lost). Checkpoints replay the node: at-least-once.")
        for idem in (False, True):
            w = new_world(crash_after_refund=True)
            app = build_refund_graph(w, idempotent=idem).compile(FileCheckpointer(tmp))
            th = f"b{idem}"
            first = run_until_failure(app, th, {"order_id": 1042})
            app.invoke(None, thread=th)
            print(f"   idempotency key {'YES' if idem else 'NO ':<4} first run: {clip(first, 50):<52} after resume: refunds {len(w['ledger'])}  -> {'correct' if len(w['ledger']) == 1 else 'BUG: paid twice'}")

        print("\n5c. Threads are isolated conversations of the same graph:")
        w = new_world()
        app = build_refund_graph(w).compile(FileCheckpointer(tmp))
        app.invoke({"order_id": 1042}, thread="ana")
        app.invoke({"order_id": 1043}, thread="bo")
        for th in ("ana", "bo"):
            v = app.get_state(th)["values"]
            print(f"   thread {th!r:<6} order {v['order_id']}, amount {v['amount']}, status {clip(v['status'], 44)!r}")

        print("\n5d. Time travel: the history of thread 'ana', and a fork that asks 'what if the policy had refunded 50%?'")
        for cp in app.history("ana"):
            print(f"   step {cp['step']}: ran {cp['ran']!s:<28} next {cp['next']}")
        w3 = new_world()
        app3 = build_refund_graph(w3).compile(app.cp)
        app3.fork("ana", 1, "ana-what-if", update={"policy": {"refund_pct": 0.5}})
        res = app3.invoke(None, thread="ana-what-if")
        print(f"   fork from step 1 with policy edited -> amount {res['amount']} (original thread: {app.get_state('ana')['values']['amount']}); the original thread is unchanged")

        print("\n5e. Version mismatch: a checkpoint written by version 1 of the graph is resumed by version 2, where the node 'notify' was renamed 'send_receipt'.")
        w = new_world(outage=True)
        v1 = build_refund_graph(w).compile(FileCheckpointer(tmp))
        run_until_failure(v1, "old", {"order_id": 1042})
        v2 = build_refund_graph(new_world(), notify_name="send_receipt").compile(v1.cp)
        try:
            v2.invoke(None, thread="old")
        except GraphError as e:
            print(f"   GraphError: {clip(e, 100)}")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print("\nReading: a checkpointer saves the state and 'what runs next' after every step, keyed by thread, so a run can be resumed after a crash, inspected, and forked. Two consequences are easy to miss.")
    print("(1) Delivery is AT-LEAST-ONCE per node: a crash between a side effect and the checkpoint replays the node (5b), so every node with a side effect needs the idempotency key from Lesson 29.")
    print("(2) Checkpoints are DATA that outlives code: change node names, state keys or reducers and old threads may not resume (5e). Version the graph with the rest of the release bundle (Lesson 27),")
    print("keep old graph versions until their threads finish, or migrate states. State must also be serialisable (here JSON), which is why nodes return plain data, not live objects or connections.")


# ======================================================================================================================
# PART 6 — Human in the loop
# ======================================================================================================================
def part6():
    banner("PART 6 — Human in the loop: interrupt(), pause, resume from a separate App object, and the 'runs twice' pitfall")
    tmp = tempfile.mkdtemp(prefix="graphlab_")
    try:
        for decision in (True, False):
            w = new_world()
            app = build_refund_graph(w, approval=True).compile(FileCheckpointer(tmp))
            th = f"order-1043-{decision}"
            out = app.invoke({"order_id": 1043}, thread=th)
            print(f"\nRun for order 1043 ($240, over the $100 limit):  returned __interrupt__ = {out['__interrupt__']}")
            print(f"   saved: next = {app.get_state(th)['next']}; refunds so far {len(w['ledger'])}  (the process could now exit; a reviewer answers hours later)")
            app_later = build_refund_graph(w, approval=True).compile(FileCheckpointer(tmp))      # a NEW App object reading the same files
            res = app_later.invoke(None, thread=th, resume=decision)
            print(f"   reviewer answers {decision}:  status {res['status']!r};  refunds {w['ledger'] or 'none'};  log {res['log']}")
        print("\nThe pitfall: code BEFORE the interrupt runs again when the node restarts on resume.")
        for before in (True, False):
            w = new_world()
            app = build_refund_graph(w, approval=True, effect_before_interrupt=before).compile(FileCheckpointer(tmp))
            th = f"audit-{before}"
            app.invoke({"order_id": 1043}, thread=th)
            app.invoke(None, thread=th, resume=True)
            print(f"   audit-counter increment placed {'BEFORE' if before else 'AFTER '} interrupt(): counter = {w['audit']}   ({'duplicated' if w['audit'] != 1 else 'exactly once'})")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print("\nReading: an interrupt is a durable pause. The graph stops, the state is saved under the thread, and ANY process with access to the checkpointer can resume it with the human's answer. That is the")
    print("approval gate of Lesson 29 implemented as structure. It also needs a checkpointer (without one there is nothing to resume). Keep nodes that interrupt small: do the side effects after the")
    print("interrupt, or make them idempotent, because on resume the node starts again from its first line (as I remember the documented behaviour; the mini engine reproduces it).")


# ======================================================================================================================
# PART 7 — Thread state vs. store
# ======================================================================================================================
class Store:
    """Cross-thread memory: values under (namespace, key). In LangGraph this is a separate 'store' object that nodes can read and write (from memory)."""

    def __init__(self):
        self.d = {}

    def put(self, ns, key, value):
        self.d[(tuple(ns), key)] = value

    def search(self, ns):
        return {k: v for (n, k), v in self.d.items() if n == tuple(ns)}


def part7():
    banner("PART 7 — Thread state versus a store: what a NEW conversation can and cannot see (Lesson 30's two scopes)")
    store = Store()
    schema = {"user": (None, ""), "messages": (add_lists, []), "greeting": (None, "")}

    def learn(s):
        for m in s["messages"]:
            mm = re.match(r"I prefer (.+)", m)
            if mm:
                store.put(("prefs", s["user"]), "contact", mm.group(1).rstrip("."))        # a write path with a (very small) policy: only user statements of the form 'I prefer ...'
        return {}

    def greet(s):
        prefs = store.search(("prefs", s["user"]))
        return {"greeting": f"Hello {s['user']}! " + (f"(I remember you prefer {prefs['contact']}.)" if prefs else "(I do not know your preferences yet.)")}
    g = Graph(schema)
    g.add_node("learn", learn).add_node("greet", greet).add_edge(START, "learn").add_edge("learn", "greet").add_edge("greet", END)
    app = g.compile(MemoryCheckpointer())
    r1 = app.invoke({"user": "ana", "messages": ["I prefer email over phone."]}, thread="monday")
    r2 = app.invoke({"user": "ana", "messages": ["Hi again."]}, thread="friday")
    r3 = app.invoke({"user": "bo", "messages": ["Hi."]}, thread="bo-1")
    print(f"   thread 'monday' (ana):  {r1['greeting']}")
    print(f"   thread 'friday' (ana):  {r2['greeting']}     thread state: messages = {r2['messages']}   <- Monday's messages are NOT here")
    print(f"   thread 'bo-1'   (bo):   {r3['greeting']}")
    print(f"   store contents: {store.d}")
    print("\nReading: the checkpointer remembers a THREAD (one conversation, resumable); the store remembers a USER across threads. They are different mechanisms with different keys and different risks:")
    print("everything in Lesson 30 about write policies, supersede keys, owner isolation, expiry and deletion applies to the store; everything in Part 5 applies to the checkpointer (and its checkpoints")
    print("also contain whatever was in the state, so they need the same access control and retention rules as any other personal data).")


# ======================================================================================================================
# PART 8 — The real LangGraph (optional)
# ======================================================================================================================
def mini_equivalent():
    schema = {"total": (None, 0.0), "pct": (None, 0.0), "amount": (None, 0.0), "approved": (None, None), "log": (add_lists, [])}
    g = Graph(schema)
    g.add_node("get_order", lambda s: {"total": 240.0, "log": ["get_order"]}).add_node("get_policy", lambda s: {"pct": 1.0, "log": ["get_policy"]})
    g.add_node("decide", lambda s: {"amount": round(s["total"] * s["pct"], 2), "log": ["decide"]})
    g.add_node("approve", lambda s: {"approved": bool(interrupt({"question": f"approve ${s['amount']}?"})), "log": ["approve"]})
    g.add_node("refund", lambda s: {"log": ["refund"]})
    g.add_edge(START, "get_order").add_edge(START, "get_policy").add_edge(["get_order", "get_policy"], "decide").add_edge("decide", "approve")
    g.add_conditional_edges("approve", lambda s: "refund" if s["approved"] else END, ["refund", END]).add_edge("refund", END)
    return g.compile(MemoryCheckpointer())


def part8():
    banner("PART 8 — The same graph on the REAL LangGraph (optional; I could not run this part where I built the lab)")
    try:
        import importlib.metadata as md
        from typing import Annotated, TypedDict
        import operator
        from langgraph.graph import StateGraph, START as LG_START, END as LG_END
        from langgraph.checkpoint.memory import MemorySaver
        from langgraph.types import Command, interrupt as lg_interrupt
    except ImportError as e:
        print(f"langgraph is not installed here ({e}). To try it:\n   python3 -m venv .venv && . .venv/bin/activate && pip install langgraph && python3 graph_lab.py")
        return
    try:
        print(f"langgraph version: {md.version('langgraph')}")

        class S(TypedDict, total=False):
            total: float
            pct: float
            amount: float
            approved: bool
            log: Annotated[list, operator.add]

        def approve(s):
            ok = lg_interrupt({"question": f"approve ${s['amount']}?"})
            return {"approved": bool(ok), "log": ["approve"]}
        g = StateGraph(S)
        g.add_node("get_order", lambda s: {"total": 240.0, "log": ["get_order"]})
        g.add_node("get_policy", lambda s: {"pct": 1.0, "log": ["get_policy"]})
        g.add_node("decide", lambda s: {"amount": round(s["total"] * s["pct"], 2), "log": ["decide"]})
        g.add_node("approve", approve)
        g.add_node("refund", lambda s: {"log": ["refund"]})
        g.add_edge(LG_START, "get_order")
        g.add_edge(LG_START, "get_policy")
        g.add_edge(["get_order", "get_policy"], "decide")
        g.add_edge("decide", "approve")
        g.add_conditional_edges("approve", lambda s: "refund" if s.get("approved") else LG_END, ["refund", LG_END])
        g.add_edge("refund", LG_END)
        app = g.compile(checkpointer=MemorySaver())
        cfg = {"configurable": {"thread_id": "t1"}}
        app.invoke({"log": []}, cfg)
        pending = app.get_state(cfg).next
        real = app.invoke(Command(resume=True), cfg)
        mini = mini_equivalent()
        mini.invoke({"log": []}, thread="t1")
        mini_pending = mini.get_state("t1")["next"]
        mini_res = mini.invoke(None, thread="t1", resume=True)
        print(f"   real LangGraph: paused before {tuple(pending)}; final amount {real.get('amount')}; log {sorted(real['log'])}")
        print(f"   mini engine   : paused before {tuple(mini_pending)}; final amount {mini_res.get('amount')}; log {sorted(mini_res['log'])}")
        same = tuple(pending) == tuple(mini_pending) and real.get("amount") == mini_res.get("amount") and sorted(real["log"]) == sorted(mini_res["log"])
        print(f"   same behaviour on this graph: {'YES' if same else 'NO - read the difference; it is the most useful thing in this lab'}")
    except Exception as e:      # the real API may differ from my memory of it
        print(f"[!] The real-LangGraph run failed: {type(e).__name__}: {e}\n    Names and signatures change between versions; compare with the current documentation.")


def main():
    for p in (part1, part2, part3, part4, part5, part6, part7):
        p()
    part8()


if __name__ == "__main__":
    main()
