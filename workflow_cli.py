# workflow_cli.py - CLI & minimal HTTP approval endpoint for Challenge 11.
import argparse
import json
import sqlite3
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from uuid import uuid4

from langgraph.types import Command

from refund_workflow import CHECKPOINT_DB, open_workflow, validate_approval_decision
from workflow_store import get_side_effects, get_transitions


def print_result(run_id: str, result: dict):
    if "__interrupt__" in result:
        intr = result["__interrupt__"][0].value
        print(f"\n[PAUSED FOR HUMAN APPROVAL] run_id={run_id}")
        print(json.dumps(intr, indent=2, ensure_ascii=False))
        print(f"\nResume later with:")
        print(f"  python workflow_cli.py decide {run_id} --action approve")
        print(f"  python workflow_cli.py decide {run_id} --action edit --amount 4200")
        print(f"  python workflow_cli.py decide {run_id} --action reject --note 'Outside policy'")
        return

    print(f"\n[COMPLETED] run_id={run_id}")
    print(f"  Order:        {result.get('order_id')}")
    print(f"  Route:        {result.get('route')} ({result.get('approval_action')})")
    print(f"  Final amount: ₹{result.get('final_amount', 0.0):,.2f}")
    if result.get("refund_receipt"):
        print(f"  Refund:       {result['refund_receipt']}")
    if result.get("notification_receipt"):
        print(f"  Email sent:   {result['notification_receipt']['message_id']} "
              f"(rounds={result.get('draft_round')}, critique_passed={result.get('critique_passed')})")
        print(f"\n--- Email Subject: {result.get('email_subject')} ---")
        print(result.get("email_body", ""))


def cmd_start(args):
    run_id = args.run_id or f"wf-{uuid4().hex[:10]}"
    cfg = {"configurable": {"thread_id": run_id}}
    init = {
        "run_id": run_id,
        "request_text": args.request,
        "requested_order_id": args.order_id or "",
        "requested_amount": args.amount,
        "step_log": [],
    }
    with open_workflow() as graph:
        result = graph.invoke(init, config=cfg)
    print_result(run_id, result)


def cmd_decide(args):
    cfg = {"configurable": {"thread_id": args.run_id}}
    decision = {
        "action": args.action,
        "approver": args.approver,
        "note": args.note or "",
    }
    if args.action == "edit":
        if args.amount is None:
            raise SystemExit("--amount is required when --action edit")
        decision["amount"] = args.amount

    with open_workflow() as graph:
        snap = graph.get_state(cfg)
        if "human_approval" not in snap.next:
            print(f"Run {args.run_id} is not waiting for approval (already finished or unknown).")
            return
        try:
            validate_approval_decision(snap.values, decision)
        except ValueError as e:
            print(f"[INVALID DECISION] {e}\nRun {args.run_id} stays paused; retry with a valid amount.")
            return
        result = graph.invoke(Command(resume=decision), config=cfg)
    print_result(args.run_id, result)


def cmd_timeline(args):
    run_id = args.run_id
    print(f"=== TIMELINE FOR {run_id} ===")

    print("\n1. State Transitions (durable audit log):")
    for t in get_transitions(run_id):
        detail = json.dumps(t["detail"], ensure_ascii=False) if t["detail"] else ""
        print(f"  [{t['time']}] {t['step']:<22} {t['status']:<10} {detail}")

    print("\n2. Side-Effect Ledger (idempotency receipts):")
    effects = get_side_effects(run_id)
    if not effects:
        print("  (none executed)")
    for e in effects:
        print(f"  [{e['time']}] key={e['key']} executions={e['executions']} result={e['result']}")

    print("\n3. LangGraph Checkpoints (super-steps):")
    cfg = {"configurable": {"thread_id": run_id}}
    with open_workflow() as graph:
        history = list(reversed(list(graph.get_state_history(cfg))))
        for snap in history:
            step = snap.metadata.get("step")
            writes = list((snap.metadata.get("writes") or {}).keys())
            print(f"  super-step={step!s:<4} writes={sorted(writes)} next={list(snap.next)}")


def cmd_pending(_args):
    with sqlite3.connect(CHECKPOINT_DB) as conn:
        rows = conn.execute("SELECT DISTINCT thread_id FROM checkpoints").fetchall()
    with open_workflow() as graph:
        found = 0
        for (tid,) in rows:
            snap = graph.get_state({"configurable": {"thread_id": tid}})
            if "human_approval" in snap.next:
                found += 1
                vals = snap.values
                print(f"  {tid}  next={list(snap.next)}  order={vals.get('order_id')}  "
                      f"proposed=₹{vals.get('computed_amount', 0):,.2f}")
        if not found:
            print("No runs currently waiting for approval.")


def cmd_verify_order(args):
    orders_seen = set()
    for i in range(1, args.runs + 1):
        run_id = f"det-{i:02d}-{uuid4().hex[:6]}"
        cfg = {"configurable": {"thread_id": run_id}}
        with open_workflow() as graph:
            graph.invoke({
                "run_id": run_id,
                "request_text": args.request,
                "requested_order_id": args.order_id or "",
                "requested_amount": args.amount,
                "step_log": [],
            }, config=cfg)
            history = list(reversed(list(graph.get_state_history(cfg))))
            # Compare deterministic super-step graph order (parallel nodes sorted within a super-step)
            supersteps = tuple(
                tuple(sorted(s.next))
                for s in history
                if s.next and "__start__" not in s.next
            )
            orders_seen.add(supersteps)
            pretty = " -> ".join("+".join(s) for s in supersteps)
            print(f"Run {i:2d} ({run_id}): {pretty}")
        if i < args.runs:
            time.sleep(args.pause)

    print(f"\nUnique super-step orders across {args.runs} runs: {len(orders_seen)}")


def cmd_serve(args):
    """HTTP approval endpoint: POST /decide/<run_id> with JSON {action, amount, approver, note}."""

    class Handler(BaseHTTPRequestHandler):
        def _reply(self, code, body):
            payload = json.dumps(body, ensure_ascii=False, default=str).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def do_POST(self):
            if not self.path.startswith("/decide/"):
                return self._reply(404, {"ok": False, "error": "not found"})

            run_id = self.path.split("/decide/", 1)[1].strip("/")
            try:
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length).decode("utf-8") or "{}")
            except (ValueError, json.JSONDecodeError):
                return self._reply(400, {"ok": False, "error": "body must be JSON"})

            action = str(body.get("action", "")).strip().lower()
            if action not in ("approve", "reject", "edit"):
                return self._reply(400, {"ok": False,
                                         "error": "action must be approve, reject or edit"})

            decision = {
                "action": action,
                "approver": str(body.get("approver", "web-approver")),
                "note": str(body.get("note", "")),
            }
            if action == "edit":
                try:
                    decision["amount"] = float(body["amount"])
                except (KeyError, TypeError, ValueError):
                    return self._reply(400, {"ok": False,
                                             "error": "edit needs a numeric 'amount'"})

            cfg = {"configurable": {"thread_id": run_id}}
            try:
                with open_workflow() as graph:
                    snap = graph.get_state(cfg)
                    if "human_approval" not in snap.next:
                        return self._reply(409, {
                            "ok": False,
                            "error": f"run {run_id} is not waiting for approval",
                        })
                    validate_approval_decision(snap.values, decision)
                    res = graph.invoke(Command(resume=decision), config=cfg)
            except ValueError as e:
                # Raised for an out-of-range edited amount.
                # The run stays paused, so the approver can send a corrected decision.
                return self._reply(400, {"ok": False, "error": str(e)})
            except Exception as e:
                return self._reply(500, {"ok": False, "error": str(e)})

            return self._reply(200, {
                "ok": True,
                "run_id": run_id,
                "final_amount": res.get("final_amount"),
                "refund_receipt": res.get("refund_receipt"),
                "notification_receipt": res.get("notification_receipt"),
            })

    server = HTTPServer(("127.0.0.1", args.port), Handler)
    print(f"Approval webhook listening on [http://127.0.0.1](http://127.0.0.1):{args.port}/decide/<run_id>")
    server.serve_forever()


def main():
    p = argparse.ArgumentParser(description="Desk Durable Refund Workflow CLI")
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("start", help="Start a refund workflow run")
    s.add_argument("request", help="Natural-language refund request")
    s.add_argument("--order-id", help="Optional explicit order ID")
    s.add_argument("--amount", type=float, help="Optional explicit INR amount")
    s.add_argument("--run-id", help="Optional custom run/thread ID")
    s.set_defaults(func=cmd_start)

    d = sub.add_parser("decide", help="Resume a paused run with approve/reject/edit")
    d.add_argument("run_id")
    d.add_argument("--action", choices=("approve", "reject", "edit"), required=True)
    d.add_argument("--amount", type=float, help="New INR amount when --action edit")
    d.add_argument("--approver", default="ops-manager")
    d.add_argument("--note", default="")
    d.set_defaults(func=cmd_decide)

    t = sub.add_parser("timeline", help="Print full transition, side-effect, and checkpoint timeline")
    t.add_argument("run_id")
    t.set_defaults(func=cmd_timeline)

    pe = sub.add_parser("pending", help="List runs paused at human approval")
    pe.set_defaults(func=cmd_pending)

    v = sub.add_parser("verify-order", help="Run the same request N times and compare step order")
    v.add_argument("request")
    v.add_argument("--order-id")
    v.add_argument("--amount", type=float)
    v.add_argument("--runs", type=int, default=10)
    v.add_argument("--pause", type=float, default=2.0)
    v.set_defaults(func=cmd_verify_order)

    sv = sub.add_parser("serve", help="Run a local HTTP approval endpoint")
    sv.add_argument("--port", type=int, default=8787)
    sv.set_defaults(func=cmd_serve)

    args = p.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()