---
name: delay-apology
description: Handle a delayed customer order by verifying order status, stock, policy, and drafting a verified apology email.
---
# Delay Apology Workflow

1. Call `get_order(order_id)` to confirm the order exists, its customer, status, and line items.
2. Call `check_stock(sku)` for the first delayed item so you can give an accurate restock/availability update.
3. Call `search_policies("shipping delay compensation")` and note exact citation IDs (e.g., `[shipping_policy.md#2]`).
4. Call `draft_email(to, subject, body)` referencing the exact verified `order_id`, stock status, and cited policy clause. Never invent dates or promise unapproved refunds.
5. Call `verify_draft(order_id, email_body)` before giving your final response.