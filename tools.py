# tools.py - the tools the model can call.
# Each tool is a normal Python function. The model never runs code itself.
import ast
import csv
import json
import operator
import sqlite3
import time
from pathlib import Path

from config import SEARCH_MODE, USE_FILTER
from search import hybrid_search

ORDERS_DB = "meridian-seed/orders.db"
CATALOG_CSV = "meridian-seed/catalog.csv"
OUTBOX = Path("outbox")                 # draft emails are saved here, never sent
LOG_FILE = Path("tool_log.jsonl")       # one line per tool call
MAX_RESULT_CHARS = 4000


def ok(data):
    return {"ok": True, "data": data}


def fail(error_type, message):
    # error_type tells the model what kind of problem it was
    return {"ok": False, "error_type": error_type, "message": message}


# ---------- tool 1: order lookup ----------

def get_order(order_id):
    db = sqlite3.connect(ORDERS_DB)
    cur = db.execute("SELECT * FROM orders WHERE id = ?", (order_id,))
    row = cur.fetchone()
    if row is None:
        db.close()
        return fail("not_found", f"no order with id {order_id}")
    order = dict(zip([d[0] for d in cur.description], row))

    cur = db.execute("SELECT line_no, sku, description, quantity, unit_price, line_total "
                     "FROM order_lines WHERE order_id = ? ORDER BY line_no", (order_id,))
    order["lines"] = [dict(zip([d[0] for d in cur.description], r)) for r in cur.fetchall()]
    db.close()
    return ok(order)


# ---------- tool 2: catalog search by words ----------

def search_catalog(query):
    words = query.lower().split()
    hits = []
    with open(CATALOG_CSV, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            text = (r["name"] + " " + r["sku"]).lower()
            if all(w in text for w in words):
                hits.append({"sku": r["sku"], "name": r["name"],
                             "unit_price_inr": r["unit_price_inr"], "stock": r["stock"]})
            if len(hits) == 5:
                break
    if not hits:
        return fail("not_found", f"no product matches {query!r}")
    return ok(hits)


# ---------- tool 3: stock check by exact SKU ----------

def check_stock(sku):
    with open(CATALOG_CSV, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["sku"].strip().upper() == sku.strip().upper():
                return ok({"sku": r["sku"], "name": r["name"],
                           "unit_price_inr": r["unit_price_inr"], "stock": r["stock"]})
    return fail("not_found", f"SKU {sku} is not in the catalog")


# ---------- tool 4: calculator (numbers and + - * / ** only, no eval) ----------

OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
       ast.Div: operator.truediv, ast.Pow: operator.pow}


def _calc(node):
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in OPS:
        right = _calc(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > 100:
            raise ValueError("exponent too large")
        return OPS[type(node.op)](_calc(node.left), right)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        return -_calc(node.operand)
    raise ValueError("only numbers and + - * / ** are allowed")


def calculate(expression):
    if len(expression) > 200:
        raise ValueError("expression is too long")
    value = _calc(ast.parse(expression, mode="eval").body)
    return ok({"expression": expression, "result": round(value, 4)})


# ---------- tool 5: policy search (the Challenge 5 search) ----------

def search_policies(query):
    rows = hybrid_search(query, 4, USE_FILTER, SEARCH_MODE)
    if not rows:
        return fail("not_found", "no policy excerpts found")
    return ok([{"id": cid, "text": text[:600]} for cid, text in rows])


# ---------- tool 6: draft an email (writes a file, sends nothing) ----------

def draft_email(to, subject, body):
    OUTBOX.mkdir(exist_ok=True)
    name = f"draft_{time.strftime('%Y%m%d_%H%M%S')}.txt"
    path = OUTBOX / name
    path.write_text(f"To: {to}\nSubject: {subject}\n\n{body}\n", encoding="utf-8")
    return ok({"saved_to": str(path), "sent": False})


# ---------- the tools the model can see ----------
# The description tells the model what the tool does, when to use it,
# when not to, and what it returns. "required" lists every argument.

TOOLS = {
    "get_order": {
        "fn": get_order,
        "description": "Look up one order by its ID, such as MS-10422. Returns status, customer, "
                       "dates, totals and lines. Use only for a specific order. Not for policies "
                       "or products.",
        "properties": {"order_id": {"type": "string"}},
    },
    "search_catalog": {
        "fn": search_catalog,
        "description": "Find products by words from the name, when the customer gives no SKU. "
                       "Returns up to 5 products. Do not use it when the SKU is known.",
        "properties": {"query": {"type": "string"}},
    },
    "check_stock": {
        "fn": check_stock,
        "description": "Get the price and stock of one product by exact SKU, such as MS-VLV0200. "
                       "Use when the SKU is known.",
        "properties": {"sku": {"type": "string"}},
    },
    "calculate": {
        "fn": calculate,
        "description": "Do arithmetic on prices, quantities or discounts. Write percentages as "
                       "decimals, for example 637500*(1-0.12). Returns the number. Not for text.",
        "properties": {"expression": {"type": "string"}},
    },
    "search_policies": {
        "fn": search_policies,
        "description": "Search Meridian's policy documents for returns, shipping, warranty, bulk "
                       "pricing, credit terms or hazardous goods. Returns excerpts with citation "
                       "ids. Not for order status or stock.",
        "properties": {"query": {"type": "string"}},
    },
    "draft_email": {
        "fn": draft_email,
        "description": "Draft an email to a customer and save it as a file. The email is NOT sent. "
                       "Use only when the user asks for an email or apology to be written.",
        "properties": {"to": {"type": "string"}, "subject": {"type": "string"},
                       "body": {"type": "string"}},
    },
}


def tool_definitions():
    # The format the Responses API expects. Every argument is required.
    return [{"type": "function", "name": name, "description": t["description"],
             "parameters": {"type": "object", "properties": t["properties"],
                            "required": list(t["properties"]),
                            "additionalProperties": False}}
            for name, t in TOOLS.items()]


def check_arguments(name, args):
    # Validation before the tool runs: the arguments must match the schema.
    expected = TOOLS[name]["properties"]
    missing = [k for k in expected if k not in args]
    extra = [k for k in args if k not in expected]
    if missing or extra:
        raise ValueError(f"missing {missing} or unexpected {extra}")
    for k, v in args.items():
        if not isinstance(v, str) or not v.strip():
            raise ValueError(f"{k} must be a non-empty string")


def execute_tool(name, arguments, started=None):
    # Runs one tool and returns (result_text, is_error). Errors go back as text,
    # so the model can read them and answer, instead of the program crashing.
    started = started or time.time()
    try:
        if name not in TOOLS:
            raise ValueError(f"unknown tool {name}")
        args = json.loads(arguments)
        check_arguments(name, args)
        result = TOOLS[name]["fn"](**args)
    except json.JSONDecodeError:
        result = fail("validation", "arguments were not valid JSON")
    except (TypeError, ValueError) as e:
        result = fail("validation", str(e))
    except sqlite3.Error as e:
        result = fail("transient", f"database error: {e}")
    except Exception as e:
        result = fail("transient", f"tool failed: {e}")

    text = json.dumps(result, ensure_ascii=False, default=str)
    if len(text) > MAX_RESULT_CHARS:
        text = text[:MAX_RESULT_CHARS] + " ...[truncated]"

    # Log every call: tool, arguments, status, time taken and result size
    entry = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "tool": name, "args": arguments,
             "ok": result["ok"], "error_type": result.get("error_type"),
             "ms": round((time.time() - started) * 1000), "result_chars": len(text)}
    with LOG_FILE.open("a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")

    status = "ok" if result["ok"] else result["error_type"]
    print(f"    -> {status} ({entry['ms']} ms, {len(text)} chars)")
    return text, not result["ok"]