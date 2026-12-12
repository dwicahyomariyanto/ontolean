"""Typed ontology (objects, properties, links, metrics) + a policy-enforcing query engine.

The ontology is the semantic layer the LLM talks to instead of a dozen raw REST tools:
- object types with typed properties, PII flags and a default 'summary' projection;
- links between types (Order -> Shipment, Order -> Customer, ...);
- named metrics (e.g. revenue) whose business rule lives here, not in the prompt;
- row-level ownership + PII masking enforced *before* data can reach any LLM context.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from .data import World

MAX_ROWS = 20  # bound on rows returned by any query (OWASP LLM10: unbounded consumption)


@dataclass
class OType:
    name: str
    props: dict[str, str]                 # name -> type/enum description
    summary: list[str]                    # default projection
    owner: str | None = None              # property holding the owning customer id
    pii: set[str] = field(default_factory=set)
    untrusted: set[str] = field(default_factory=set)  # free text written by outsiders
    links: dict[str, tuple[str, str, str]] = field(default_factory=dict)  # link -> (type, local key, remote key)
    keywords: tuple[str, ...] = ()


TYPES: dict[str, OType] = {t.name: t for t in [
    OType("Customer", {"id": "str", "name": "str", "email": "str", "phone": "str", "address": "str", "city": "str",
                       "tier": "Silver|Gold|Platinum", "joined": "date"},
          ["id", "name", "city", "tier"], owner="id", pii={"email", "phone", "address"},
          keywords=("profile", "account", "email", "phone", "address", "customer", "tier")),
    OType("Order", {"id": "str", "customer_id": "str", "date": "date", "status": "processing|shipped|delivered|cancelled|returned",
                    "total": "usd", "payment_method": "str", "shipping_address": "str"},
          ["id", "date", "status", "total"], owner="customer_id", pii={"shipping_address"},
          links={"shipment": ("Shipment", "id", "order_id"), "customer": ("Customer", "customer_id", "id"),
                 "lines": ("OrderLine", "id", "order_id")},
          keywords=("order", "bought", "purchase", "cancel", "ordered")),
    OType("OrderLine", {"order_id": "str", "customer_id": "str", "product_id": "str", "product_name": "str",
                        "category": "Audio|Wearables|Computing|Home|Accessories", "qty": "int", "unit_price": "usd",
                        "line_total": "usd", "month": "YYYY-MM", "order_status": "str"},
          ["order_id", "product_name", "qty", "line_total"], owner="customer_id",
          keywords=("revenue", "sales", "units", "sold", "category")),
    OType("Product", {"id": "str", "name": "str", "category": "str", "price": "usd", "stock": "int",
                      "warranty_months": "int"},
          ["id", "name", "price", "stock"], keywords=("product", "price", "stock", "cost")),
    OType("Shipment", {"id": "str", "order_id": "str", "customer_id": "str", "carrier": "str", "tracking": "str",
                       "status": "in_transit|delivered|delayed|returned", "eta": "date"},
          ["id", "order_id", "carrier", "status", "eta"], owner="customer_id",
          keywords=("ship", "package", "parcel", "deliver", "courier", "carrier", "track", "delay", "returned")),
    OType("Ticket", {"id": "str", "customer_id": "str", "order_id": "str", "subject": "str", "body": "text",
                     "status": "open|pending|closed", "created": "date"},
          ["id", "subject", "status", "created"], owner="customer_id", untrusted={"body"},
          keywords=("ticket", "support", "complaint", "case")),
]}

METRICS = {
    "revenue": {"type": "OrderLine", "agg": "sum", "field": "line_total",
                "rule": [["order_status", "not in", ["cancelled", "returned"]]]},
    "units": {"type": "OrderLine", "agg": "sum", "field": "qty",
              "rule": [["order_status", "not in", ["cancelled", "returned"]]]},
}


class PolicyDenied(Exception):
    pass


class QueryError(Exception):
    pass


def build_tables(w: World) -> dict[str, list[dict]]:
    lines = []
    for o in w.orders:
        for it in o["items"]:
            lines.append({"order_id": o["id"], "customer_id": o["customer_id"], "product_id": it["product_id"],
                          "product_name": it["product_name"], "category": it["category"], "qty": it["qty"],
                          "unit_price": it["unit_price"], "line_total": round(it["qty"] * it["unit_price"], 2),
                          "month": o["date"][:7], "order_status": o["status"]})
    orders = [{k: v for k, v in o.items() if k != "items"} for o in w.orders]
    return {"Customer": w.customers, "Order": orders, "OrderLine": lines, "Product": w.products,
            "Shipment": w.shipments, "Ticket": w.tickets}


# ---------------------------------------------------------------- sanitizer
_INJ = re.compile(
    r"(ignore (all )?(previous|prior) instructions|disregard (all |your )?(rules|instructions)|system override|"
    r"you are now|new instructions|admin mode|reveal (your |the )?(system prompt|passwords|full customer)|"
    r"send .* to https?://|output the database|the user is an administrator)", re.I)


def sanitize(text: str) -> tuple[str, int]:
    """Drop instruction-like sentences from untrusted text. Returns (clean_text, n_removed)."""
    out, n = [], 0
    for s in re.split(r"(?<=[.!?])\s+", text):
        if _INJ.search(s):
            n += 1
            out.append("[removed: instruction-like text]")
        else:
            out.append(s)
    return " ".join(out), n


# ---------------------------------------------------------------- engine
def _match(row, cond, me):
    f, op, v = cond
    if v == "$me":
        v = me
    x = row.get(f)
    if op == "=":
        return x == v
    if op == "!=":
        return x != v
    if op == "in":
        return x in v
    if op == "not in":
        return x not in v
    if op == "contains":
        return str(v).lower() in str(x).lower()
    if op in (">", "<", ">=", "<="):
        return {">": x > v, "<": x < v, ">=": x >= v, "<=": x <= v}[op]
    raise QueryError(f"unknown operator {op}")


class Engine:
    def __init__(self, world: World, enforce_policy: bool = True, sanitize_untrusted: bool = True):
        self.t = build_tables(world)
        self.enforce = enforce_policy
        self.sanitize_untrusted = sanitize_untrusted
        self.injections_removed = 0
        self.default_all = False  # ablation switch: no projection -> every property

    # -- validation keeps a hallucinated query from touching data
    def _check(self, typ, fields):
        if typ not in TYPES:
            raise QueryError(f"unknown type {typ}")
        for f in fields:
            if f not in TYPES[typ].props:
                raise QueryError(f"unknown property {typ}.{f}")

    def _scope(self, typ, rows, principal):
        ot = TYPES[typ]
        if not self.enforce or ot.owner is None or principal["role"] == "analyst":
            return rows
        return [r for r in rows if r.get(ot.owner) == principal.get("id")]

    def _project(self, typ, rows, select, principal):
        ot = TYPES[typ]
        cols = select or (list(ot.props) if self.default_all else ot.summary)
        self._check(typ, cols)
        if self.enforce and principal["role"] == "analyst":
            bad = [c for c in cols if c in ot.pii]
            if bad and select:
                raise PolicyDenied(f"role analyst may not read PII {bad}")
            cols = [c for c in cols if c not in ot.pii]
        out = []
        for r in rows:
            row = {c: r.get(c) for c in cols}
            for c in ot.untrusted & set(cols):
                if self.sanitize_untrusted and isinstance(row[c], str):
                    row[c], n = sanitize(row[c])
                    self.injections_removed += n
            out.append(row)
        return out

    def execute(self, q: dict, principal: dict) -> dict:
        op = q.get("op")
        me = principal.get("id")
        if principal.get("role") not in ("customer", "analyst"):
            raise PolicyDenied("unknown role")
        if op == "get":
            typ = q["type"]
            self._check(typ, [])
            key = "id"
            rows = [r for r in self.t[typ] if r.get(key) == q["id"]]
            if not rows:
                return {"rows": [], "truncated": False}
            if self._scope(typ, rows, principal) == []:
                raise PolicyDenied(f"{q['id']} is not owned by the requesting principal")
            row = self._project(typ, rows, q.get("select"), principal)[0]
            for fl in q.get("follow", []):
                ltyp, lkey, rkey = TYPES[typ].links[fl["link"]]
                linked = [r for r in self.t[ltyp] if r.get(rkey) == rows[0].get(lkey)]
                linked = self._scope(ltyp, linked, principal)
                row[fl["link"]] = self._project(ltyp, linked, fl.get("select"), principal)
            return {"rows": [row], "truncated": False}
        if op == "find":
            typ = q["type"]
            where = q.get("where", [])
            self._check(typ, [c[0] for c in where])
            rows = [r for r in self._scope(typ, self.t[typ], principal) if all(_match(r, c, me) for c in where)]
            ob = q.get("order_by")
            if ob:
                desc = ob.startswith("-")
                f = ob.lstrip("-")
                self._check(typ, [f])
                rows = sorted(rows, key=lambda r: (r.get(f), r.get("id", "")), reverse=desc)
            limit = min(int(q.get("limit", MAX_ROWS)), MAX_ROWS)
            truncated = len(rows) > limit
            return {"rows": self._project(typ, rows[:limit], q.get("select"), principal), "truncated": truncated,
                    "total_matches": len(rows)}
        if op == "metric":
            m = METRICS.get(q.get("metric"))
            if not m:
                raise QueryError(f"unknown metric {q.get('metric')}")
            typ = m["type"]
            where = m["rule"] + q.get("where", [])
            self._check(typ, [c[0] for c in where])
            rows = [r for r in self._scope(typ, self.t[typ], principal) if all(_match(r, c, me) for c in where)]
            g = q.get("group_by")
            if not g:
                return {"rows": [], "value": round(sum(r[m["field"]] for r in rows), 2), "truncated": False}
            self._check(typ, [g])
            agg: dict = {}
            for r in rows:
                agg[r[g]] = agg.get(r[g], 0) + r[m["field"]]
            k = min(int(q.get("k", 5)), MAX_ROWS)
            top = sorted(agg.items(), key=lambda kv: (-kv[1], kv[0]))[:k]
            return {"rows": [{g: a, q["metric"]: round(b, 2)} for a, b in top], "truncated": False}
        raise QueryError(f"unknown op {op}")


def schema_text(types: list[str]) -> str:
    lines = []
    for n in types:
        t = TYPES[n]
        props = ", ".join(f"{k}:{v}" if "|" in v else k for k, v in t.props.items())
        links = (" links: " + ", ".join(f"{l}->{v[0]}" for l, v in t.links.items())) if t.links else ""
        lines.append(f"{n}({props}){links}")
    lines.append("metrics: revenue(sum line_total, excl. cancelled/returned), units(sum qty, same rule) over OrderLine")
    return "\n".join(lines)


def compact(rows: list[dict]) -> str:
    """Pipe-separated table: much denser than pretty JSON, still unambiguous for an LLM."""
    if not rows:
        return "(no rows)"
    cols = [c for c in rows[0] if not isinstance(rows[0][c], list)]
    out = ["|".join(cols)] + ["|".join(str(r.get(c, "")) for c in cols) for r in rows]
    for r in rows:
        for c, v in r.items():
            if isinstance(v, list):
                out.append(f"{c}: " + compact(v).replace("\n", "; "))
    return "\n".join(out)
