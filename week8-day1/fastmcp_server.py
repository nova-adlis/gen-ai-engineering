#!/usr/bin/env python3
"""
The same support-desk server written with the OFFICIAL MCP Python SDK (FastMCP).

STATUS: NOT RUN BY ME. The 'mcp' package is not installed in the environment where this lesson was written and the sandbox has no network, so I could only check that this file parses.
The SDK API changes between releases; if an import or decorator fails, read the current SDK documentation (https://modelcontextprotocol.io) and adjust.

Install and test (in a virtual environment):
    python3 -m venv .venv-mcp && source .venv-mcp/bin/activate
    pip install "mcp[cli]"
    python3 mcp_build_lab.py --no-llm --connect "python3 fastmcp_server.py"      # runs the Part 5 contract suite against THIS server
    mcp dev fastmcp_server.py                                                   # the SDK's inspector (optional)

What the SDK does for you that the lab's mini-framework did by hand: JSON Schema from type hints (with pydantic Field constraints), argument validation, error mapping to isError results,
the stdio transport, protocol negotiation. What it does NOT do for you: scopes, idempotency, output caps, audit, path confinement, rate limits: those are still your code.
"""

from typing import Annotated, Literal

from mcp.server.fastmcp import FastMCP
from pydantic import Field

mcp = FastMCP("support-desk")

LIMIT = 100.0
ORDERS = {
    1001: dict(status="delivered", total=145.0, refunded=0.0),
    1002: dict(status="shipped", total=89.0, refunded=0.0),
    1003: dict(status="processing", total=60.0, refunded=0.0),
    1004: dict(status="delivered", total=30.0, refunded=30.0),
    1005: dict(status="delivered", total=200.0, refunded=0.0),
}
IDEM: dict[str, tuple[tuple[int, float], dict]] = {}


@mcp.tool()
def get_order(order_id: Annotated[int, Field(ge=1000, description="Order id, for example 1001.")]) -> dict:
    """Look up one order by id and return its status, total and refunded amount."""
    o = ORDERS.get(order_id)
    if not o:
        raise ValueError(f"No such order: {order_id}")          # the SDK turns an exception into an isError result
    return dict(o)


@mcp.tool()
def search_orders(status: Annotated[Literal["delivered", "shipped", "processing"], Field(description="Order status to match.")],
                  limit: Annotated[int, Field(ge=1, le=10, description="Maximum number of ids to return (1 to 10).")] = 5) -> dict:
    """List order ids that have a given status."""
    return {"order_ids": [i for i, o in ORDERS.items() if o["status"] == status][:limit]}


@mcp.tool()
def issue_refund(order_id: Annotated[int, Field(ge=1000, description="Order id, for example 1001.")],
                 amount: Annotated[float, Field(gt=0, description="Amount in euros, greater than 0.")],
                 idempotency_key: Annotated[str, Field(description="Unique key for this logical request; reuse the same key when retrying it.")]) -> dict:
    """Refund an amount in euros on a delivered order. Limited to 100 euros per call and to the unrefunded balance."""
    fp = (order_id, amount)
    if idempotency_key in IDEM:
        prev_fp, prev = IDEM[idempotency_key]
        if prev_fp != fp:
            raise ValueError("This idempotency key was already used for a different request.")
        return dict(prev, replayed=True)
    o = ORDERS.get(order_id)
    if not o:
        raise ValueError(f"No such order: {order_id}")
    if o["status"] != "delivered":
        raise ValueError(f"Order {order_id} is {o['status']}; only delivered orders can be refunded.")
    if amount > LIMIT:
        raise ValueError(f"Amount {amount:g} exceeds the limit of {LIMIT:g} euros per call.")
    if amount > o["total"] - o["refunded"] + 1e-9:
        raise ValueError(f"Amount exceeds the unrefunded balance ({o['total'] - o['refunded']:g}).")
    o["refunded"] += amount
    res = {"refunded": amount, "order_id": order_id, "balance": o["total"] - o["refunded"]}
    IDEM[idempotency_key] = (fp, res)
    return res


@mcp.resource("policy://refunds")
def refund_policy() -> str:
    """The refund policy."""
    return "Refunds: delivered orders only; at most 100 euros per call; never more than total minus already refunded."


@mcp.prompt()
def refund_review(order_id: str) -> str:
    """Checks a refund request against the policy."""
    return f"Review the refund request for order {order_id} against policy://refunds."


if __name__ == "__main__":
    mcp.run(transport="stdio")
