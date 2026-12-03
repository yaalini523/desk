---
name: monthly-order-report
description: Analyze CSV or order data inside /workspace using sandboxed Python and produce a summary table.
---
# Monthly Order Report Workflow

1. Inspect files available in `/workspace` using `run_python`.
2. Write a clean Python script in `run_python` to compute totals, counts by category/status, and top items—never estimate arithmetic manually.
3. Include a self-check assertion inside your script verifying row counts and non-negative totals.
4. Present the verified figures in a concise Markdown table.