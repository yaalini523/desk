# harness.py - the event log. Every step of a run is appended to a JSONL file
# before the next action, so a killed run can be resumed.
import json
import time
from pathlib import Path

SESSIONS_DIR = Path("sessions")


class EventLog:
    def __init__(self, run_id):
        self.run_id = run_id
        SESSIONS_DIR.mkdir(exist_ok=True)
        self.path = SESSIONS_DIR / f"{run_id}.jsonl"

    def append(self, kind, **data):
        # One line per event. Flushed to disk immediately, so a kill loses nothing written.
        event = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "kind": kind, **data}
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(event, ensure_ascii=False, default=str) + "\n")
            f.flush()

    def read_all(self):
        if not self.path.exists():
            return []
        events = []
        for line in self.path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                events.append(json.loads(line))
        return events


def rebuild_items(events):
    # If compaction occurred, replay only from the latest compaction checkpoint.
    compactions = [i for i, e in enumerate(events) if e["kind"] == "compacted"]
    if compactions:
        events = events[compactions[-1]:]

    results = {e["call_id"]: e["output"] for e in events if e["kind"] == "tool_result"}
    items = []

    for e in events:
        kind = e["kind"]
        if kind == "compacted":
            items = list(e["items"])
        elif kind == "system":
            items.append({"role": "system", "content": e["content"]})
        elif kind == "prior":
            items.extend(e["items"])
        elif kind == "user":
            items.append({"role": "user", "content": e["content"]})
        elif kind == "assistant":
            items.append({"role": "assistant", "content": e["content"]})
        elif kind == "model_output":
            items.extend(e["items"])
            # Ensure every function_call in model_output has a matching output,
            # even if the process died before logging tool_requested for later calls.
            for out_item in e["items"]:
                if out_item.get("type") == "function_call":
                    cid = out_item.get("call_id")
                    if cid and cid not in results:
                        items.append({
                            "type": "function_call_output",
                            "call_id": cid,
                            "output": json.dumps({
                                "ok": False,
                                "error_type": "interrupted",
                                "message": "The process stopped before this call finished. "
                                           "Check state before repeating it.",
                            }),
                        })
        elif kind == "tool_result":
            items.append({
                "type": "function_call_output",
                "call_id": e["call_id"],
                "output": e["output"],
            })
    return items


def rebuild_loaded_tools(events, catalogue):
    loaded = {}
    for e in events:
        if e["kind"] == "tools_loaded":
            for name in e.get("names", []):
                if name in catalogue:
                    loaded[name] = catalogue[name]
    return loaded


def rebuild_calls(events):
    return [(e["name"], e["arguments"]) for e in events if e["kind"] == "tool_requested"]


def rebuild_context_state(events, ctx):
    """Restore verified_orders, drafts, and self_verified so on_stop works after resume."""
    results = {e["call_id"]: e["output"] for e in events if e["kind"] == "tool_result"}
    for e in events:
        if e["kind"] != "tool_requested":
            continue
        output = results.get(e["call_id"])
        if output is None:
            continue
        try:
            args = json.loads(e.get("arguments", "{}"))
        except json.JSONDecodeError:
            continue
        try:
            data = json.loads(output)
        except (TypeError, ValueError):
            data = None
        ok = not (isinstance(data, dict) and data.get("ok") is False)
        name = e["name"]

        if name == "get_order" and ok and args.get("order_id"):
            ctx.verified_orders.add(str(args["order_id"]).upper())
        elif name == "draft_email" and ok:
            ctx.drafts.append({
                "to": args.get("to", ""),
                "subject": args.get("subject", ""),
                "body": args.get("body", ""),
            })
            ctx.wrote_anything = True
        elif name == "verify_draft" and ok:
            ctx.self_verified = True


def original_question(events, fallback=""):
    for e in events:
        if e["kind"] == "user":
            return e["content"]
    return fallback


def last_step(events):
    steps = [e["step"] for e in events if e["kind"] == "model_output"]
    return max(steps) if steps else 0