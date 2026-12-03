# mcp_server.py - the meridian-ops MCP server.
# Run over stdio (local):  python mcp_server.py
# Run over HTTP (remote):  python mcp_server.py --http
# Rule: never print to stdout here. Logs go to stderr.

import argparse
import hmac
import json
import os
import sys
from contextvars import ContextVar
from pathlib import Path

import uvicorn
from dotenv import load_dotenv
from mcp.server.fastmcp import FastMCP

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

# Existing tools.py uses paths relative to the project folder.
os.chdir(BASE_DIR)

import tools

POLICY_DIR = Path("meridian-seed/policies")
MEMORY_DIR = Path("memory")
MEMORY_FILE = MEMORY_DIR / "customers.json"


def log(msg):
    print(msg, file=sys.stderr, flush=True)


# Tokens come from the environment, never from the code.
#   MCP_READ_TOKEN  : can call read tools
#   MCP_WRITE_TOKEN : can call read and write tools

READ_TOKEN = os.getenv("MCP_READ_TOKEN", "")
WRITE_TOKEN = os.getenv("MCP_WRITE_TOKEN", "")

SCOPE_OF = {}

# HTTP requests carry their permission in request context.
REQUEST_PERMISSION = ContextVar("request_permission", default=None)

HTTP_MODE = False
STDIO_PERMISSION = "read"

mcp = FastMCP(
    "meridian-ops",
    stateless_http=True,
    json_response=True,
)


# ---------- HTTP authentication ----------

def tokens_match(received, expected):
    return bool(received and expected) and hmac.compare_digest(
        received.encode("utf-8"),
        expected.encode("utf-8"),
    )


def permission_for_token(token):
    if tokens_match(token, WRITE_TOKEN):
        return "write"
    if tokens_match(token, READ_TOKEN):
        return "read"
    return None


class BearerAuth:
    """Validate the Authorization header before a request reaches MCP."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        # Forward lifespan events to the MCP application.
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        auth_headers = [
            value
            for name, value in scope.get("headers", [])
            if name.lower() == b"authorization"
        ]

        permission = None

        if len(auth_headers) == 1:
            header = auth_headers[0].decode("latin-1")
            scheme, separator, token = header.partition(" ")

            if separator and scheme.lower() == "bearer":
                permission = permission_for_token(token)

        if permission is None:
            log("HTTP request denied: missing or invalid credential")

            await send({
                "type": "http.response.start",
                "status": 401,
                "headers": [
                    (b"content-type", b"text/plain; charset=utf-8"),
                    (b"www-authenticate", b"Bearer"),
                ],
            })

            await send({
                "type": "http.response.body",
                "body": b"Unauthorized",
            })
            return

        context_token = REQUEST_PERMISSION.set(permission)

        try:
            await self.app(scope, receive, send)
        finally:
            REQUEST_PERMISSION.reset(context_token)


# ---------- Tool permissions ----------

def scope_check(tool_name):
    needed = SCOPE_OF.get(tool_name, "write")

    permission = (
        REQUEST_PERMISSION.get()
        if HTTP_MODE
        else STDIO_PERMISSION
    )

    if permission == "write":
        return None

    if needed == "read" and permission == "read":
        return None

    return f"{tool_name} needs {needed} permission"


def guarded(name, fn):
    denied = scope_check(name)

    if denied:
        log(f"denied: {denied}")
        # FastMCP reports this as a tool error.
        # The business function is never called.
        raise PermissionError(denied)

    log(f"call: {name}")
    return json.dumps(fn(), ensure_ascii=False, default=str)


# ---------- tools ----------

@mcp.tool()
def get_order(order_id: str) -> str:
    """Look up one order by its ID, such as MS-10422. Returns status, customer, dates,
    totals and lines. Use only for a specific order. Not for policies or products."""
    return guarded("get_order", lambda: tools.get_order(order_id))


SCOPE_OF["get_order"] = "read"


@mcp.tool()
def search_catalog(query: str) -> str:
    """Find products by words from the name, when the customer gives no SKU.
    Returns up to 5 products. Do not use it when the SKU is known."""
    return guarded("search_catalog", lambda: tools.search_catalog(query))


SCOPE_OF["search_catalog"] = "read"


@mcp.tool()
def check_stock(sku: str) -> str:
    """Get the price and stock of one product by exact SKU, such as MS-VLV0200.
    Use when the SKU is known."""
    return guarded("check_stock", lambda: tools.check_stock(sku))


SCOPE_OF["check_stock"] = "read"


@mcp.tool()
def calculate(expression: str) -> str:
    """Do arithmetic on prices, quantities or discounts. Write percentages as decimals,
    for example 637500*(1-0.12). Not for text."""
    return guarded("calculate", lambda: tools.calculate(expression))


SCOPE_OF["calculate"] = "read"


@mcp.tool()
def search_policies(query: str) -> str:
    """Search Meridian's policy documents for returns, shipping, warranty, bulk pricing,
    credit terms or hazardous goods. Returns excerpts with citation ids.
    Not for order status or stock."""
    return guarded("search_policies", lambda: tools.search_policies(query))


SCOPE_OF["search_policies"] = "read"


@mcp.tool()
def draft_email(to: str, subject: str, body: str) -> str:
    """Draft an email and save it as a file. The email is NOT sent.
    Use only when the user asks for an email or apology to be written."""
    return guarded(
        "draft_email",
        lambda: tools.draft_email(to, subject, body),
    )


SCOPE_OF["draft_email"] = "write"

@mcp.tool()
def cancel_order(order_id: str, reason: str, dry_run: bool = True) -> str:
    """Cancel an existing order by ID. Destructive: needs approval. Leave dry_run as true
    to only report what would be cancelled. Set dry_run to false only when the user has
    asked for the cancellation to happen."""
    def cancel():
        if dry_run:
            return {"ok": True, "dry_run": True, "order_id": order_id,
                    "would_cancel": True, "reason": reason}
        return {"ok": True, "dry_run": False, "order_id": order_id,
                "status": "cancelled", "reason": reason}
    return guarded("cancel_order", cancel)


SCOPE_OF["cancel_order"] = "write"


@mcp.tool()
def refund(order_id: str, amount: float, reason: str) -> str:
    """Issue a refund in INR for an order. Amounts above 10,000 are refused by the server."""
    def issue():
        if amount > 10000:
            raise ValueError(f"refund of {amount} exceeds the server limit of 10000")
        return {"ok": True, "order_id": order_id, "refunded_inr": amount, "reason": reason}
    return guarded("refund", issue)


SCOPE_OF["refund"] = "write"


# ---------- per-customer long-term memory ----------

FORBIDDEN_MEMORY_KEYS = {
    "password", "secret", "api_key", "token", "access_token",
    "private_key", "credit_card", "card_number", "cvv",
}


def memory_key_allowed(key):
    return key.lower().strip().replace("-", "_") not in FORBIDDEN_MEMORY_KEYS


def find_forbidden_keys(value, path=""):
    # Walks nested dicts and lists, so a secret cannot hide one level down.
    found = []
    if isinstance(value, dict):
        for k, v in value.items():
            if not memory_key_allowed(str(k)):
                found.append(f"{path}{k}")
            found += find_forbidden_keys(v, f"{path}{k}.")
    elif isinstance(value, list):
        for i, v in enumerate(value):
            found += find_forbidden_keys(v, f"{path}{i}.")
    return found


def customer_key(customer):
    return customer.strip().lower()


def load_customer_memory():
    if not MEMORY_FILE.exists():
        return {}
    try:
        data = json.loads(MEMORY_FILE.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except json.JSONDecodeError:
        return {}


def save_customer_memory(data):
    MEMORY_DIR.mkdir(exist_ok=True)
    MEMORY_FILE.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


@mcp.tool()
def read_customer_memory(customer: str) -> str:
    """Read remembered preferences and open facts for one customer.
    Use only when relevant to the current customer request."""
    def read():
        record = load_customer_memory().get(customer_key(customer), {})
        return {"ok": True, "customer": customer, "memory": record}
    return guarded("read_customer_memory", read)


SCOPE_OF["read_customer_memory"] = "read"


@mcp.tool()
def write_customer_memory(customer: str, facts: dict) -> str:
    """Store new customer preferences or facts. Never store passwords, tokens,
    payment card data or other secrets."""
    def write():
        if not isinstance(facts, dict):
            raise ValueError("facts must be an object")
        bad = find_forbidden_keys(facts)
        if bad:
            raise ValueError(f"refused to store sensitive keys: {bad}")
        data = load_customer_memory()
        data[customer_key(customer)] = facts
        save_customer_memory(data)
        return {"ok": True, "customer": customer, "stored": facts}
    return guarded("write_customer_memory", write)


SCOPE_OF["write_customer_memory"] = "write"


@mcp.tool()
def update_customer_memory(customer: str, facts: dict) -> str:
    """Update selected fields in an existing customer memory record.
    Never store passwords, tokens, payment card data or other secrets."""
    def update():
        if not isinstance(facts, dict):
            raise ValueError("facts must be an object")
        bad = find_forbidden_keys(facts)
        if bad:
            raise ValueError(f"refused to store sensitive keys: {bad}")
        data = load_customer_memory()
        record = data.get(customer_key(customer), {})
        record.update(facts)
        data[customer_key(customer)] = record
        save_customer_memory(data)
        return {"ok": True, "customer": customer, "stored": record}
    return guarded("update_customer_memory", update)


SCOPE_OF["update_customer_memory"] = "write"

# ---------- resources: the policy documents ----------

@mcp.resource("policies://list")
def list_policies() -> str:
    """The names of all policy documents."""
    return "\n".join(f.name for f in sorted(POLICY_DIR.glob("*.md")))


@mcp.resource("policies://{name}")
def read_policy(name: str) -> str:
    """The full text of one policy document, such as returns_policy_2026.md."""
    path = (POLICY_DIR / name).resolve()

    if (
        path.parent != POLICY_DIR.resolve()
        or path.suffix != ".md"
        or not path.exists()
    ):
        raise ValueError(f"no policy named {name}")

    return path.read_text(encoding="utf-8")


# ---------- prompt ----------

@mcp.prompt()
def delay_apology(order_id: str) -> str:
    """Instructions for handling a delayed order."""
    return (
        f"Check order {order_id}. If it is delayed, check whether its first item is "
        "in stock. Then draft an apology email to the customer that quotes the "
        "delay policy. Do not send the email."
    )


# ---------- startup ----------

def main():
    global HTTP_MODE, STDIO_PERMISSION

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--http",
        action="store_true",
        help="serve over HTTP instead of stdio",
    )
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument(
        "--stdio-scope",
        choices=("read", "write"),
        default="read",
        help="permissions for the locally launched stdio server",
    )
    args = parser.parse_args()

    HTTP_MODE = args.http
    STDIO_PERMISSION = args.stdio_scope

    if HTTP_MODE:
        if not READ_TOKEN or not WRITE_TOKEN:
            sys.exit(
                "Set MCP_READ_TOKEN and MCP_WRITE_TOKEN in .env "
                "before using --http"
            )

        if tokens_match(READ_TOKEN, WRITE_TOKEN):
            sys.exit(
                "MCP_READ_TOKEN and MCP_WRITE_TOKEN must be different"
            )

        log(f"serving HTTP on port {args.port}")

        app = BearerAuth(mcp.streamable_http_app())

        uvicorn.run(
            app,
            host="127.0.0.1",
            port=args.port,
            log_level="info",
        )
    else:
        log(f"serving stdio with {STDIO_PERMISSION} permission")
        mcp.run(transport="stdio")


if __name__ == "__main__":
    main()