# workflow_store.py - idempotency ledger, durable transition timeline, and order lookup.
import json
import sqlite3
import time
from pathlib import Path

LEDGER_DB = Path("refund_ledger.db")
ORDERS_DB = Path("meridian-seed/orders.db")


def _conn() -> sqlite3.Connection:
    conn = sqlite3.connect(LEDGER_DB, timeout=30)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL;")
    return conn


def init_store():
    with _conn() as conn:
        conn.executescript("""
            CREATE TABLE IF NOT EXISTS side_effects (
                idempotency_key TEXT PRIMARY KEY,
                run_id          TEXT NOT NULL,
                step_name       TEXT NOT NULL,
                payload_json    TEXT NOT NULL,
                result_json     TEXT NOT NULL,
                status          TEXT NOT NULL DEFAULT 'done',
                execution_count INTEGER NOT NULL DEFAULT 1,
                created_at      TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS transitions (
                id          INTEGER PRIMARY KEY AUTOINCREMENT,
                run_id      TEXT NOT NULL,
                step_name   TEXT NOT NULL,
                status      TEXT NOT NULL,
                detail_json TEXT NOT NULL,
                dedupe_key  TEXT UNIQUE,
                created_at  TEXT NOT NULL
            );
        """)
        # Older ledgers were created without the status column. Add it if missing.
        cols = {r["name"] for r in conn.execute("PRAGMA table_info(side_effects)")}
        if "status" not in cols:
            conn.execute("ALTER TABLE side_effects ADD COLUMN status TEXT NOT NULL DEFAULT 'done'")


def record_transition(run_id: str, step_name: str, status: str,
                      detail: dict | None = None, dedupe_key: str | None = None):
    init_store()
    now = time.strftime("%Y-%m-%d %H:%M:%S")
    payload = json.dumps(detail or {}, ensure_ascii=False, default=str)
    with _conn() as conn:
        if dedupe_key:
            conn.execute(
                """INSERT OR IGNORE INTO transitions
                   (run_id, step_name, status, detail_json, dedupe_key, created_at)
                   VALUES (?, ?, ?, ?, ?, ?)""",
                (run_id, step_name, status, payload, dedupe_key, now),
            )
        else:
            conn.execute(
                """INSERT INTO transitions
                   (run_id, step_name, status, detail_json, created_at)
                   VALUES (?, ?, ?, ?, ?)""",
                (run_id, step_name, status, payload, now),
            )


def execute_idempotent(idempotency_key: str, run_id: str, step_name: str,
                       payload: dict, fn) -> tuple[dict, bool]:
    """Run side effect `fn()` at most once per idempotency_key.

    Order of operations:
      1. Write a 'pending' row BEFORE the side effect.
      2. Run fn().
      3. Mark the row 'done' with the result.

    If the process dies after step 1 but before step 3, the next attempt finds a
    'pending' row and refuses to run again, because the side effect may have happened.
    Returns (result_dict, was_replayed).
    """
    init_store()
    now = time.strftime("%Y-%m-%d %H:%M:%S")
    payload_json = json.dumps(payload, ensure_ascii=False, default=str)

    with _conn() as conn:
        row = conn.execute(
            "SELECT status, result_json FROM side_effects WHERE idempotency_key = ?",
            (idempotency_key,),
        ).fetchone()
        if row is not None:
            if row["status"] == "done":
                return json.loads(row["result_json"]), True
            raise RuntimeError(
                f"Side effect {idempotency_key} is pending from an earlier attempt. "
                "It may already have happened. Check the external system before retrying."
            )
        try:
            conn.execute(
                """INSERT INTO side_effects
                   (idempotency_key, run_id, step_name, payload_json, result_json,
                    status, execution_count, created_at)
                   VALUES (?, ?, ?, ?, '{}', 'pending', 0, ?)""",
                (idempotency_key, run_id, step_name, payload_json, now),
            )
        except sqlite3.IntegrityError:
            raise RuntimeError(f"Side effect {idempotency_key} was claimed by another attempt.")

    try:
        result = fn()
    except Exception:
        # fn() raised, so the side effect did not happen. Release the claim so a retry can run.
        with _conn() as conn:
            conn.execute(
                "DELETE FROM side_effects WHERE idempotency_key = ? AND status = 'pending'",
                (idempotency_key,),
            )
        raise

    with _conn() as conn:
        conn.execute(
            """UPDATE side_effects
               SET status = 'done', result_json = ?, execution_count = 1
               WHERE idempotency_key = ?""",
            (json.dumps(result, ensure_ascii=False, default=str), idempotency_key),
        )
    return result, False


def get_transitions(run_id: str) -> list[dict]:
    init_store()
    with _conn() as conn:
        rows = conn.execute(
            "SELECT id, step_name, status, detail_json, created_at "
            "FROM transitions WHERE run_id = ? ORDER BY id ASC",
            (run_id,),
        ).fetchall()
    return [
        {
            "id": r["id"],
            "step": r["step_name"],
            "status": r["status"],
            "detail": json.loads(r["detail_json"]),
            "time": r["created_at"],
        }
        for r in rows
    ]


def get_side_effects(run_id: str) -> list[dict]:
    init_store()
    with _conn() as conn:
        rows = conn.execute(
            "SELECT idempotency_key, step_name, payload_json, result_json, status, "
            "execution_count, created_at "
            "FROM side_effects WHERE run_id = ? ORDER BY created_at ASC",
            (run_id,),
        ).fetchall()
    return [
        {
            "key": r["idempotency_key"],
            "step": r["step_name"],
            "payload": json.loads(r["payload_json"]),
            "result": json.loads(r["result_json"]),
            "status": r["status"],
            "executions": r["execution_count"],
            "time": r["created_at"],
        }
        for r in rows
    ]


def load_order(order_id: str) -> dict | None:
    """Read one order from meridian-seed/orders.db, with its lines."""
    target = order_id.strip().upper()
    if not ORDERS_DB.exists():
        return None
    conn = sqlite3.connect(ORDERS_DB)
    conn.row_factory = sqlite3.Row
    try:
        row = conn.execute(
            "SELECT * FROM orders WHERE UPPER(id) = ?", (target,)
        ).fetchone()
        if row is None:
            return None
        order = dict(row)
        order["order_id"] = order["id"]
        order["total_inr"] = order.get("total")
        lines = conn.execute(
            "SELECT line_no, sku, description, quantity, unit_price, line_total "
            "FROM order_lines WHERE UPPER(order_id) = ? ORDER BY line_no",
            (target,),
        ).fetchall()
        order["lines"] = [dict(r) for r in lines]
        return order
    finally:
        conn.close()