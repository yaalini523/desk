# hooks.py - pre-tool, post-tool, and on-stop callbacks (audit log + verification gate).
import json
import re
import time
from dataclasses import dataclass, field
from pathlib import Path

LOGS_DIR = Path("logs")
AUDIT_FILE = LOGS_DIR / "audit.jsonl"
ORDER_ID_RE = re.compile(r"\bMS-\d+\b")


@dataclass
class RunContext:
    run_id: str
    mode: str
    question: str
    verified_orders: set = field(default_factory=set)
    drafts: list = field(default_factory=list)
    wrote_anything: bool = False
    self_verified: bool = False
    stop_blocks: int = 0


class AuditLogHook:
    """Logs every tool decision, tool execution, and stop decision to logs/audit.jsonl."""

    def _write(self, record: dict):
        LOGS_DIR.mkdir(exist_ok=True)
        entry = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), **record}
        with AUDIT_FILE.open("a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False, default=str) + "\n")

    def pre_tool(self, ctx: RunContext, name: str, args: dict, decision: str):
        self._write({
            "event": "pre_tool",
            "run_id": ctx.run_id,
            "mode": ctx.mode,
            "tool": name,
            "args": args,
            "permission": decision,
        })
        return {"action": "allow", "args": args}

    def post_tool(self, ctx: RunContext, name: str, args: dict, result: str, duration_ms: int):
        self._write({
            "event": "post_tool",
            "run_id": ctx.run_id,
            "tool": name,
            "result_chars": len(result),
            "duration_ms": duration_ms,
        })
        return result

    def on_stop(self, ctx: RunContext, final_text: str):
        self._write({
            "event": "on_stop",
            "run_id": ctx.run_id,
            "verified_orders": sorted(ctx.verified_orders),
            "drafts_count": len(ctx.drafts),
            "self_verified": ctx.self_verified,
        })
        return {"action": "allow"}


class VerifyBeforeFinishHook:
    """Tracks verified orders/drafts and blocks finishing until outputs are verified."""

    def pre_tool(self, ctx: RunContext, name: str, args: dict, decision: str):
        return {"action": "allow", "args": args}

    def post_tool(self, ctx: RunContext, name: str, args: dict, result: str, duration_ms: int):
        try:
            data = json.loads(result)
        except (TypeError, ValueError):
            data = None

        ok = not (isinstance(data, dict) and data.get("ok") is False)

        if name == "get_order" and ok and args.get("order_id"):
            ctx.verified_orders.add(str(args["order_id"]).upper())

        if name == "draft_email" and ok:
            ctx.drafts.append({
                "to": args.get("to", ""),
                "subject": args.get("subject", ""),
                "body": args.get("body", ""),
            })
            ctx.wrote_anything = True

        if name in ("cancel_order", "refund", "write_file", "edit_file", "run_python") and ok:
            ctx.wrote_anything = True

        if name == "verify_draft" and ok:
            ctx.self_verified = True

        return result

    def on_stop(self, ctx: RunContext, final_text: str):
        # Cap retries so the stop hook can never trap the loop forever.
        if ctx.stop_blocks >= 2:
            return {"action": "allow"}

        # Rule 1: Every draft email must reference a real order verified via get_order.
        for draft in ctx.drafts:
            text = f"{draft['subject']}\n{draft['body']}"
            mentioned = set(ORDER_ID_RE.findall(text.upper()))
            if not mentioned:
                ctx.stop_blocks += 1
                return {
                    "action": "block",
                    "reason": (
                        "Verification failed: your drafted email does not reference any order ID. "
                        "Look up the real order with get_order, update the draft, and verify it."
                    ),
                }
            unverified = mentioned - ctx.verified_orders
            if unverified:
                ctx.stop_blocks += 1
                return {
                    "action": "block",
                    "reason": (
                        f"Verification failed: drafted email references unverified order ID(s) "
                        f"{sorted(unverified)}. Call get_order to confirm the order exists."
                    ),
                }

        # Rule 2: If a draft or write action was produced, require explicit self-verification.
        if ctx.drafts and not ctx.self_verified:
            ctx.stop_blocks += 1
            return {
                "action": "block",
                "reason": (
                    "Self-verification required: call verify_draft before finishing to confirm "
                    "the order ID, recipient, and policy citations."
                ),
            }

        return {"action": "allow"}


class HookManager:
    def __init__(self, hooks=None):
        self.hooks = list(hooks or [AuditLogHook(), VerifyBeforeFinishHook()])

    def run_pre_tool(self, ctx: RunContext, name: str, args: dict, decision: str):
        current_args = dict(args)
        for h in self.hooks:
            res = h.pre_tool(ctx, name, current_args, decision)
            action = res.get("action", "allow")
            if action == "block":
                return "block", current_args, res.get("reason", "blocked by pre_tool hook")
            if action == "modify":
                current_args = res.get("args", current_args)
        return "allow", current_args, ""

    def run_post_tool(self, ctx: RunContext, name: str, args: dict, result: str, duration_ms: int):
        current = result
        for h in self.hooks:
            current = h.post_tool(ctx, name, args, current, duration_ms)
        return current

    def run_on_stop(self, ctx: RunContext, final_text: str):
        for h in self.hooks:
            res = h.on_stop(ctx, final_text)
            if res.get("action") == "block":
                return "block", res.get("reason", "blocked by on_stop hook")
        return "allow", ""