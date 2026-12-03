# permissions.py - tool permission policies, argument rules, and runtime modes.
import json

MODES = ("read-only", "ask-on-write", "auto")

# Allowed in every mode except read-only blocks anything that is not in this set.
READ_TOOLS = {
    "find_tools",
    "load_skill",
    "read_scratchpad",
    "update_scratchpad",     # internal notes file, not an external action
    "read_tool_result",
    "verify_draft",
    "get_order",
    "search_catalog",
    "check_stock",
    "calculate",
    "search_policies",
    "read_customer_memory",
    "read_file",
    "read_text_file",
    "read_media_file",
    "read_multiple_files",
    "list_directory",
    "list_directory_with_sizes",
    "directory_tree",
    "search_files",
    "get_file_info",
    "list_allowed_directories",
}

# These always need approval, in ask-on-write AND auto.
ALWAYS_ASK_TOOLS = {
    "cancel_order",
    "delete_file",
    "write_file",
    "edit_file",
    "append_file",
    "move_file",
    "copy_file",
    "create_directory",
    "run_python",            # code execution: always confirm
}

REFUND_DENY_ABOVE = 10000
REFUND_ASK_ABOVE = 5000


def evaluate_permission(tool_name: str, arguments: dict, mode: str) -> tuple[str, str]:
    """Return (decision, reason) where decision is 'allow', 'ask', or 'deny'."""
    if mode not in MODES:
        return "deny", f"unknown permission mode: {mode}"

    if tool_name in READ_TOOLS:
        return "allow", "read-only tool"

    if mode == "read-only":
        return "deny", f"'{tool_name}' is blocked in read-only mode"

    # Argument rules for refunds apply in ask-on-write and auto.
    if tool_name == "refund":
        try:
            amount = float(arguments.get("amount", 0))
        except (TypeError, ValueError):
            return "deny", "refund amount must be a number"
        if amount > REFUND_DENY_ABOVE:
            return "deny", f"refund of ₹{amount:,.2f} exceeds hard limit of ₹{REFUND_DENY_ABOVE:,}"
        if amount > REFUND_ASK_ABOVE:
            return "ask", f"refund of ₹{amount:,.2f} exceeds ₹{REFUND_ASK_ABOVE:,} and requires approval"

    if tool_name in ALWAYS_ASK_TOOLS:
        return "ask", f"'{tool_name}' is a high-impact action and always requires confirmation"

    if mode == "ask-on-write":
        return "ask", f"write tool '{tool_name}' requires confirmation in ask-on-write mode"

    return "allow", f"allowed in {mode} mode"


def ask_user_approval(tool_name: str, arguments: dict, reason: str) -> bool:
    """Block on terminal confirmation. Suspend-and-approve (Step 4) replaces this later."""
    print("\n[PERMISSION GATE]")
    print(f"  Tool:   {tool_name}")
    print(f"  Args:   {json.dumps(arguments, ensure_ascii=False)}")
    print(f"  Reason: {reason}")
    try:
        answer = input("  Approve this action? [y/N]: ").strip().lower()
    except (EOFError, KeyboardInterrupt):
        return False
    return answer in ("y", "yes")