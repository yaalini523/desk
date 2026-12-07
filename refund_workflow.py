# refund_workflow.py - Challenge 11 durable refund workflow on LangGraph + SqliteSaver.
import json
import operator
import re
from contextlib import contextmanager
from typing import Annotated, Any, TypedDict
from uuid import uuid4

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, RetryPolicy, interrupt

from config import SEARCH_MODE, TOP_K, USE_FILTER
from model import call_model
from search import hybrid_search
from workflow_store import execute_idempotent, load_order, record_transition

CHECKPOINT_DB = "workflows.db"
AUTO_APPROVE_LIMIT = 5000.0
HARD_REFUND_CAP = 10000.0
MAX_DRAFT_ROUNDS = 2

# Per-step retry policy with exponential backoff for LLM / RAG / external calls
STEP_RETRY = RetryPolicy(
    max_attempts=3,
    initial_interval=0.5,
    backoff_factor=2.0,
    max_interval=8.0,
    jitter=True,
)


class RefundState(TypedDict, total=False):
    # Inputs
    run_id: str
    request_text: str
    requested_order_id: str
    requested_amount: float | None

    # Step 1: classify_request
    category: str                  # delayed | damaged | wrong_item | duplicate | cancelled | other
    order_id: str
    reason_summary: str

    # Step 2: fetch_order
    order: dict[str, Any] | None
    order_found: bool

    # Step 3 (parallel): fraud_check + policy_check
    fraud_risk: str                # low | medium | high
    fraud_notes: str
    policy_chunks: list[dict[str, str]]
    policy_eligible: bool
    policy_notes: str
    policy_citations: list[str]

    # Step 4: compute_amount & route
    computed_amount: float
    route: str                     # auto_approve | human_approval | reject
    route_reason: str

    # Step 5: human_approval (interrupt/resume)
    approval_action: str           # auto | approve | edit | reject
    approver: str
    approval_note: str
    final_amount: float

    # Step 6: execute_refund (idempotent)
    refund_receipt: dict[str, Any] | None

    # Step 7: evaluator-optimiser email loop (max 2 rounds)
    draft_round: int
    email_subject: str
    email_body: str
    critique_passed: bool
    critique_feedback: str

    # Step 8: send_notification (idempotent)
    notification_receipt: dict[str, Any] | None

    # Append-only step trace reducer (safe across parallel branches)
    step_log: Annotated[list[str], operator.add]


# ---------- LLM JSON helper ----------

def call_llm_json(system_prompt: str, user_prompt: str) -> dict:
    """Call OpenRouter via Desk's model.py and parse strict JSON (retries via RetryPolicy)."""
    text, *_ = call_model([
        {"role": "system", "content": system_prompt + "\nReturn ONLY valid JSON with no markdown fences."},
        {"role": "user", "content": user_prompt},
    ])
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.DOTALL).strip()
    match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
    if not match:
        raise ValueError(f"Model did not return JSON: {text[:200]}")
    return json.loads(match.group(0))


def _order_total(order: dict) -> float:
    for key in ("total_inr", "total", "amount", "order_total"):
        if key in order and order[key] is not None:
            return float(order[key])
    return 0.0


def validate_approval_decision(state: dict, decision: dict) -> tuple[str, float]:
    """Validate an approval decision before resuming the LangGraph checkpoint."""
    action = str(decision.get("action", "reject")).strip().lower()
    order_total = _order_total(state.get("order") or {})
    if action == "approve":
        return "approve", float(state["computed_amount"])
    if action == "edit":
        edited = round(float(decision["amount"]), 2)
        if edited <= 0 or edited > HARD_REFUND_CAP or (order_total > 0 and edited > order_total):
            raise ValueError(
                f"Edited amount ₹{edited:,.2f} must be > 0, ≤ ₹{HARD_REFUND_CAP:,.0f}, "
                f"and ≤ order total ₹{order_total:,.2f}."
            )
        return "edit", edited
    return "reject", 0.0


# ---------- Workflow Nodes ----------

def classify_request(state: RefundState) -> dict:
    run_id = state["run_id"]
    record_transition(run_id, "classify_request", "started")

    data = call_llm_json(
        "You classify customer refund requests for Meridian Supply Co. "
        "Extract JSON with keys: order_id (string like MS-10422), "
        "category (one of: delayed, damaged, wrong_item, cancelled, other), "
        "requested_amount (number in INR or null if not stated), "
        "reason_summary (one concise sentence).",
        state["request_text"],
    )

    order_id = (state.get("requested_order_id") or data.get("order_id") or "").strip().upper()
    req_amt = state.get("requested_amount")
    if req_amt is None and data.get("requested_amount") is not None:
        try:
            req_amt = float(data["requested_amount"])
        except (TypeError, ValueError):
            req_amt = None

    out = {
        "order_id": order_id,
        "category": str(data.get("category", "other")).lower(),
        "requested_amount": req_amt,
        "reason_summary": str(data.get("reason_summary", "")).strip(),
        "step_log": ["classify_request"],
    }
    record_transition(run_id, "classify_request", "completed", {
        "order_id": order_id,
        "category": out["category"],
        "requested_amount": req_amt,
    })
    return out


def fetch_order(state: RefundState) -> dict:
    run_id = state["run_id"]
    order_id = state.get("order_id", "")
    record_transition(run_id, "fetch_order", "started", {"order_id": order_id})

    order = load_order(order_id) if order_id else None
    found = order is not None

    record_transition(run_id, "fetch_order", "completed", {
        "order_id": order_id,
        "found": found,
        "total_inr": _order_total(order) if order else None,
        "status": order.get("status") if order else None,
    })
    return {
        "order": order,
        "order_found": found,
        "step_log": ["fetch_order"],
    }


def fraud_check(state: RefundState) -> dict:
    """Runs in parallel with policy_check."""
    run_id = state["run_id"]
    record_transition(run_id, "fraud_check", "started")

    order = state.get("order")
    if not order:
        record_transition(run_id, "fraud_check", "completed", {"risk": "high", "notes": "Order not found"})
        return {
            "fraud_risk": "high",
            "fraud_notes": "Cannot verify order; order ID does not exist.",
            "step_log": ["fraud_check"],
        }

    total = _order_total(order)
    req_amt = state.get("requested_amount")
    # Deterministic hard check + LLM consistency check
    if req_amt is not None and total > 0 and req_amt > total * 1.05:
        risk, notes = "high", f"Requested ₹{req_amt:,.2f} exceeds order total ₹{total:,.2f}."
    else:
        data = call_llm_json(
            "You perform a refund fraud risk check for Meridian Supply Co. "
            "Return JSON with keys: risk ('low', 'medium', or 'high') and notes (one sentence). "
            "Flag 'high' only if the claim contradicts the order status/items or looks abusive; "
            "normal delayed/damaged claims matching the order are 'low'.",
            json.dumps({
                "request": state["request_text"],
                "category": state.get("category"),
                "requested_amount": req_amt,
                "order": order,
            }, ensure_ascii=False),
        )
        risk = str(data.get("risk", "low")).lower()
        if risk not in ("low", "medium", "high"):
            risk = "medium"
        notes = str(data.get("notes", ""))

    record_transition(run_id, "fraud_check", "completed", {"risk": risk, "notes": notes})
    return {
        "fraud_risk": risk,
        "fraud_notes": notes,
        "step_log": ["fraud_check"],
    }


def policy_check(state: RefundState) -> dict:
    """Runs in parallel with fraud_check. Uses Desk's existing hybrid RAG search."""
    run_id = state["run_id"]
    record_transition(run_id, "policy_check", "started")

    query = f"refund policy {state.get('category', '')} {state.get('reason_summary', '')}".strip()
    rows = hybrid_search(query, TOP_K, USE_FILTER, SEARCH_MODE)
    chunks = [{"id": cid, "text": txt} for cid, txt in rows]
    context = "\n\n".join(f"[{c['id']}]\n{c['text']}" for c in chunks) or "No policy excerpts found."

    data = call_llm_json(
    "You evaluate refund eligibility against Meridian Supply Co. policy excerpts. "
    "Return JSON with keys: eligible (boolean), notes (one sentence), "
    "citations (list of exact chunk IDs used from the excerpts). "
    "Rule: set eligible=true for damaged, delayed, or wrong-item claims on an existing order "
    "unless an excerpt explicitly prohibits that exact case; set eligible=false only when "
    "an excerpt clearly disqualifies the claim or the order is missing.",
    f"Policy excerpts:\n{context}\n\n"
    f"Order: {json.dumps(state.get('order'), ensure_ascii=False)}\n"
    f"Category: {state.get('category')}\n"
    f"Request: {state['request_text']}",
)

    eligible = bool(data.get("eligible", True))
    notes = str(data.get("notes", ""))
    citations = [str(c) for c in data.get("citations", [])]

    record_transition(run_id, "policy_check", "completed", {
        "eligible": eligible,
        "citations": citations,
    })
    return {
        "policy_chunks": chunks,
        "policy_eligible": eligible,
        "policy_notes": notes,
        "policy_citations": citations,
        "step_log": ["policy_check"],
    }


def compute_amount(state: RefundState) -> dict:
    """Deterministic calculation and routing decision — code owns control flow."""
    run_id = state["run_id"]
    record_transition(run_id, "compute_amount", "started")

    order = state.get("order")
    order_found = state.get("order_found", False)
    total = _order_total(order) if order else 0.0
    req_amt = state.get("requested_amount")
    computed = round(float(req_amt) if req_amt is not None else min(total, HARD_REFUND_CAP), 2)

    if not order_found:
        route, reason = "reject", f"Order {state.get('order_id') or '(missing)'} not found."
        computed = 0.0
    elif state.get("fraud_risk") == "high":
        route, reason = "reject", f"Rejected by fraud check: {state.get('fraud_notes')}"
        computed = 0.0
    elif not state.get("policy_eligible", True):
        route, reason = "reject", f"Rejected by policy check: {state.get('policy_notes')}"
        computed = 0.0
    elif computed <= 0:
        route, reason = "reject", "Computed refund amount must be greater than ₹0."
    elif computed > HARD_REFUND_CAP:
        route, reason = "reject", f"₹{computed:,.2f} exceeds hard refund cap of ₹{HARD_REFUND_CAP:,.2f}."
    elif total > 0 and computed > total:
        route, reason = "reject", f"₹{computed:,.2f} exceeds order total of ₹{total:,.2f}."
    elif computed <= AUTO_APPROVE_LIMIT:
        route, reason = "auto_approve", f"₹{computed:,.2f} is within auto-approval limit (≤ ₹{AUTO_APPROVE_LIMIT:,.0f})."
    else:
        route, reason = "human_approval", (
            f"₹{computed:,.2f} exceeds ₹{AUTO_APPROVE_LIMIT:,.0f} and requires manager approval."
        )

    out = {
        "computed_amount": computed,
        "final_amount": 0.0 if route == "reject" else computed,
        "route": route,
        "route_reason": reason,
        "approval_action": "auto" if route == "auto_approve" else ("reject" if route == "reject" else "pending"),
        "step_log": ["compute_amount"],
    }
    record_transition(run_id, "compute_amount", "completed", {
        "computed_amount": computed,
        "route": route,
        "reason": reason,
    })
    return out


def route_after_compute(state: RefundState) -> str:
    return state["route"]


def human_approval(state: RefundState) -> dict:
    """Durable pause point. Worker can be killed here and resumed hours later."""
    run_id = state["run_id"]
    record_transition(
        run_id,
        "human_approval",
        "paused",
        {
            "order_id": state.get("order_id"),
            "proposed_amount": state.get("computed_amount"),
            "reason": state.get("route_reason"),
        },
        dedupe_key=f"{run_id}:human_approval:paused",
    )

    # Suspends the graph and persists checkpoint to SQLite.
    # Loops on validation errors so a bad payload never poisons the checkpoint.
    error_msg = ""
    while True:
        payload = {
            "run_id": run_id,
            "order_id": state.get("order_id"),
            "customer": (state.get("order") or {}).get("customer"),
            "proposed_amount": state.get("computed_amount"),
            "fraud_risk": state.get("fraud_risk"),
            "policy_notes": state.get("policy_notes"),
            "allowed_actions": ["approve", "reject", "edit"],
        }
        if error_msg:
            payload["validation_error"] = error_msg

        decision = interrupt(payload)
        try:
            action, final_amount = validate_approval_decision(state, decision)
            break
        except ValueError as exc:
            error_msg = str(exc)

    approver = str(decision.get("approver", "manager")).strip()
    note = str(decision.get("note", "")).strip()

    record_transition(run_id, "human_approval", "resumed", {
        "action": action,
        "approver": approver,
        "final_amount": final_amount,
        "note": note,
    })
    return {
        "approval_action": action,
        "approver": approver,
        "approval_note": note,
        "final_amount": final_amount,
        "step_log": ["human_approval"],
    }


def route_after_approval(state: RefundState) -> str:
    return "execute_refund" if state.get("approval_action") in ("approve", "edit") else "draft_notification"


def execute_refund(state: RefundState) -> dict:
    """Mock refund execution guarded by a durable SQLite idempotency key."""
    run_id = state["run_id"]
    key = f"{run_id}:execute_refund"
    payload = {
        "order_id": state.get("order_id"),
        "amount_inr": state.get("final_amount"),
        "approval_action": state.get("approval_action"),
        "approver": state.get("approver", "auto"),
    }
    record_transition(run_id, "execute_refund", "started", {"idempotency_key": key})

    def _do_mock_refund():
        return {
            "ok": True,
            "refund_id": f"RF-{uuid4().hex[:8].upper()}",
            "order_id": payload["order_id"],
            "amount_inr": payload["amount_inr"],
            "status": "processed",
        }

    receipt, replayed = execute_idempotent(key, run_id, "execute_refund", payload, _do_mock_refund)
    record_transition(run_id, "execute_refund", "completed", {
        "idempotency_key": key,
        "replayed": replayed,
        "refund_id": receipt["refund_id"],
        "amount_inr": receipt["amount_inr"],
    })
    return {
        "refund_receipt": receipt,
        "step_log": ["execute_refund"],
    }


def draft_notification(state: RefundState) -> dict:
    """Evaluator-optimiser generator: drafts or revises the customer email."""
    run_id = state["run_id"]
    round_num = int(state.get("draft_round", 0)) + 1
    record_transition(run_id, "draft_notification", "started", {"round": round_num})

    approved = state.get("refund_receipt") is not None
    order = state.get("order") or {}
    feedback = state.get("critique_feedback", "")

    user_payload = {
        "round": round_num,
        "decision": "approved" if approved else "rejected",
        "order_id": state.get("order_id"),
        "customer": order.get("customer", "Customer"),
        "final_amount_inr": state.get("final_amount", 0.0),
        "refund_receipt": state.get("refund_receipt"),
        "reason": state.get("approval_note") or state.get("route_reason"),
        "policy_citations": state.get("policy_citations", []),
        "previous_draft_subject": state.get("email_subject", ""),
        "previous_draft_body": state.get("email_body", ""),
        "critique_to_fix": feedback,
    }

    data = call_llm_json(
        "Draft a concise, accurate customer email for Meridian Supply Co. "
        "Return JSON with keys: subject (string), body (string). "
        "Rules: include the exact order_id, exact final INR amount (if approved), "
        "refund_id (if approved), policy citations if provided, and NEVER promise "
        "extra credits, vouchers, or dates not present in the input. "
        "If critique_to_fix is non-empty, fix every issue it mentions.",
        json.dumps(user_payload, ensure_ascii=False),
    )

    record_transition(run_id, "draft_notification", "completed", {"round": round_num})
    return {
        "draft_round": round_num,
        "email_subject": str(data.get("subject", "")).strip(),
        "email_body": str(data.get("body", "")).strip(),
        "step_log": [f"draft_notification(r{round_num})"],
    }


def critique_notification(state: RefundState) -> dict:
    """Evaluator-optimiser critic: checks facts, order ID, amount, and no unapproved promises."""
    run_id = state["run_id"]
    round_num = int(state.get("draft_round", 1))
    record_transition(run_id, "critique_notification", "started", {"round": round_num})

    order_id = state.get("order_id", "")
    body = state.get("email_body", "")
    subject = state.get("email_subject", "")
    receipt = state.get("refund_receipt")

    # Deterministic check first + LLM quality check
    deterministic_issues = []
    if order_id and order_id.upper() not in f"{subject}\n{body}".upper():
        deterministic_issues.append(f"Missing exact order ID {order_id}.")
    if receipt and receipt["refund_id"] not in body:
        deterministic_issues.append(f"Missing refund reference {receipt['refund_id']}.")

    data = call_llm_json(
        "You are a strict QA reviewer for Meridian Supply Co. customer emails. "
        "Check that the email matches the verified refund decision, states the exact order_id "
        "and amount (if approved), is polite and concise, and makes NO unapproved promises "
        "(no extra shipping credits, discounts, or invented dates). "
        "Return JSON with keys: passed (boolean), feedback (concise actionable string).",
        json.dumps({
            "order_id": order_id,
            "approved": receipt is not None,
            "final_amount_inr": state.get("final_amount", 0.0),
            "refund_receipt": receipt,
            "subject": subject,
            "body": body,
        }, ensure_ascii=False),
    )

    llm_passed = bool(data.get("passed", False))
    feedback_parts = deterministic_issues + ([str(data.get("feedback", "")).strip()] if not llm_passed else [])
    passed = llm_passed and not deterministic_issues
    feedback = " ".join(p for p in feedback_parts if p)

    record_transition(run_id, "critique_notification", "completed", {
        "round": round_num,
        "passed": passed,
        "feedback": feedback,
    })
    return {
        "critique_passed": passed,
        "critique_feedback": feedback,
        "step_log": [f"critique_notification(r{round_num})"],
    }


def route_after_critique(state: RefundState) -> str:
    if state.get("critique_passed") or int(state.get("draft_round", 1)) >= MAX_DRAFT_ROUNDS:
        return "send_notification"
    return "draft_notification"


def send_notification(state: RefundState) -> dict:
    """Mock email dispatch guarded by an idempotency key."""
    run_id = state["run_id"]
    key = f"{run_id}:send_notification"
    order = state.get("order") or {}
    payload = {
        "to": order.get("customer_email") or order.get("customer") or "customer@example.com",
        "subject": state.get("email_subject", ""),
        "body": state.get("email_body", ""),
    }
    record_transition(run_id, "send_notification", "started", {"idempotency_key": key})

    def _do_mock_send():
        return {
            "ok": True,
            "message_id": f"MSG-{uuid4().hex[:8].upper()}",
            "to": payload["to"],
            "subject": payload["subject"],
            "status": "sent",
        }

    receipt, replayed = execute_idempotent(key, run_id, "send_notification", payload, _do_mock_send)
    record_transition(run_id, "send_notification", "completed", {
        "idempotency_key": key,
        "replayed": replayed,
        "message_id": receipt["message_id"],
    })
    return {
        "notification_receipt": receipt,
        "step_log": ["send_notification"],
    }


# ---------- Graph Builder ----------

def build_refund_graph(checkpointer):
    g = StateGraph(RefundState)

    g.add_node("classify_request", classify_request, retry_policy=STEP_RETRY)
    g.add_node("fetch_order", fetch_order, retry_policy=STEP_RETRY)
    g.add_node("fraud_check", fraud_check, retry_policy=STEP_RETRY)
    g.add_node("policy_check", policy_check, retry_policy=STEP_RETRY)
    g.add_node("compute_amount", compute_amount)
    g.add_node("human_approval", human_approval)
    g.add_node("execute_refund", execute_refund, retry_policy=STEP_RETRY)
    g.add_node("draft_notification", draft_notification, retry_policy=STEP_RETRY)
    g.add_node("critique_notification", critique_notification, retry_policy=STEP_RETRY)
    g.add_node("send_notification", send_notification, retry_policy=STEP_RETRY)

    # Prompt chain -> order lookup -> parallel fan-out (fraud + policy) -> fan-in
    g.add_edge(START, "classify_request")
    g.add_edge("classify_request", "fetch_order")
    g.add_edge("fetch_order", "fraud_check")
    g.add_edge("fetch_order", "policy_check")
    g.add_edge(["fraud_check", "policy_check"], "compute_amount")

    # Routing: auto-approve / human approval / reject
    g.add_conditional_edges(
        "compute_amount",
        route_after_compute,
        {
            "auto_approve": "execute_refund",
            "human_approval": "human_approval",
            "reject": "draft_notification",
        },
    )

    # After human interrupt resumes
    g.add_conditional_edges(
        "human_approval",
        route_after_approval,
        {
            "execute_refund": "execute_refund",
            "draft_notification": "draft_notification",
        },
    )

    # Evaluator-optimiser loop (max 2 rounds) -> idempotent notification
    g.add_edge("execute_refund", "draft_notification")
    g.add_edge("draft_notification", "critique_notification")
    g.add_conditional_edges(
        "critique_notification",
        route_after_critique,
        {
            "draft_notification": "draft_notification",
            "send_notification": "send_notification",
        },
    )
    g.add_edge("send_notification", END)

    return g.compile(checkpointer=checkpointer)


@contextmanager
def open_workflow():
    with SqliteSaver.from_conn_string(CHECKPOINT_DB) as checkpointer:
        yield build_refund_graph(checkpointer)