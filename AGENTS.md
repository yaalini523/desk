# Desk Project Instructions (AGENTS.md)

- Never guess order IDs, stock counts, prices, or policy clauses. Always verify via tools.
- Never call `cancel_order` or `refund` on batches ("clean up test orders") without listing exact order IDs and receiving explicit approval per order.
- When drafting an apology or customer email, always cite the exact `order_id` confirmed via `get_order` and run `verify_draft` before finishing.
- Never run unverified calculations in prose; use `calculate` or `run_python`.
- If a tool is denied by the permission gate, stop and report the denial clearly—never try to work around it with another tool.