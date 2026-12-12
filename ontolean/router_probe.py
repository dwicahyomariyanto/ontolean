"""Held-out router probe: phrasings written *after* the router rules were frozen.

The fast path is only safe if it either compiles the right query or declines (falls back to
the LLM planner). A confident wrong compile is the dangerous failure, so we count it separately.
"""
from __future__ import annotations

from .agents.ontolean_agent import OntoLeanAgent
from .data import build_world


def probes(w):
    o = next(x for x in w.orders if x["id"] in w.shipment_of)
    p = w.products[3]
    return [  # (question, expected intent or None = should defer to planner/doc path)
        (f"yo where's {o['id']} at", None),
        (f"tracking for {o['id']} pls", "order_shipping"),
        (f"did {o['id']} ship yet", None),
        (f"cost of the {p['name']}?", "product"),
        (f"is the {p['name']} still sold out?", None),
        ("Audio sales for March 2026", "revenue"),
        ("what did I buy recently", None),
        ("give me my 4 latest orders", "recent"),
        (f"show the address for order {o['id']}", "order_address"),
        (f"what's the warranty on the {p['name']}", "product"),
        (f"has {o['id']} been cancelled?", None),
        (f"What is the return policy for order {o['id']}?", None),
        ("Which courier handles express shipping?", "doc"),
        (f"What's the status of the refund for order {o['id']}?", None),
        ("top 3 products by revenue in March 2026", None),
        ("Top 3 best-selling products in 2026-02", None),
        ("how many units of wearables did we sell in april 2026", None),
        ("Is there a fee for returning something I opened?", "doc"),
    ]


def run():
    w = build_world()
    agent = OntoLeanAgent(w, llm=None)
    rows = []
    for q, want in probes(w):
        got, _ = agent.route(q, {})
        if got == want:
            outcome = "correct"
        elif got is None or (want is None and got == "doc"):
            outcome = "safe_fallback"
        else:
            outcome = "WRONG_fast_path"
        rows.append({"question": q, "expected": want, "routed": got, "outcome": outcome})
    return rows


if __name__ == "__main__":
    import collections
    import json

    rows = run()
    for r in rows:
        print(f"{r['outcome']:16s} expected={str(r['expected']):15s} got={str(r['routed']):15s} {r['question']}")
    print(json.dumps(collections.Counter(r["outcome"] for r in rows)))
