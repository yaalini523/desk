import json
from pathlib import Path

from prompts import SYSTEM_PROMPT, EXTRACT_PROMPT

TOKEN_LIMIT = 2000
SESSIONS_DIR = Path("sessions")


def new_history():
    return []


def add_turn(history, role, content):
    history.append({"role": role, "content": content})


def remove_data(history):
    history[:] = [m for m in history if not m.get("pinned")]


def set_data(history, lines):
    # Replaces any pinned data. There is only ever one data message.
    remove_data(history)
    text = (f"Order records ({len(lines)}), one JSON object per line. "
            "Use them to answer my questions:\n" + "\n".join(lines))
    history.append({"role": "user", "content": text, "pinned": True, "lines": list(lines)})


def data_lines(history):
    # The records currently pinned in this session.
    for m in history:
        if m.get("pinned"):
            return list(m.get("lines", []))
    return []


def data_count(history):
    return len(data_lines(history))


def estimate_tokens(text):
    return max(1, len(text) // 4)   # rough rule: about 4 characters per token


def window(history):
    # Pinned messages are always kept. Other messages are kept newest first,
    # until the budget left after the pinned messages is used up.
    costs = [estimate_tokens(m["content"]) for m in history]
    pinned_cost = sum(c for m, c in zip(history, costs) if m.get("pinned"))
    budget = TOKEN_LIMIT - pinned_cost
    last = len(history) - 1
    keep, total, full = set(), 0, False

    for i in range(last, -1, -1):
        m = history[i]
        if m.get("pinned"):
            keep.add(i)
            continue
        if full:
            continue
        if i != last and total + costs[i] > budget:
            full = True
            continue
        keep.add(i)
        total += costs[i]

    # The API only accepts role and content, so drop the extra fields.
    return [{"role": m["role"], "content": m["content"]}
            for i, m in enumerate(history) if i in keep]


def build_messages(history):
    return [{"role": "system", "content": SYSTEM_PROMPT}] + window(history)


def extract_messages(email_text):
    # Extraction uses its own messages, not the chat history.
    return [{"role": "user", "content": EXTRACT_PROMPT + "\n\nEmail:\n" + email_text}]


def repair_messages(messages, bad_output, error):
    # Show the model its own bad answer and the exact error, then ask for a fix.
    return messages + [
        {"role": "assistant", "content": bad_output},
        {"role": "user", "content": "That was not valid for the schema. Error:\n"
                                    + error + "\nReturn the corrected JSON object only."},
    ]


def save_session(history, name):
    SESSIONS_DIR.mkdir(exist_ok=True)
    path = SESSIONS_DIR / f"{name}.json"
    path.write_text(json.dumps(history, indent=2, ensure_ascii=False), encoding="utf-8")
    return path


def load_session(name):
    path = SESSIONS_DIR / f"{name}.json"
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def valid_name(name):
    return bool(name) and name.replace("_", "").replace("-", "").isalnum()

def last_policy_turn(history):
    # The most recent /policy exchange, or None.
    for i in range(len(history) - 1, -1, -1):
        if history[i].get("policy") and history[i]["role"] == "assistant":
            return history[i - 1], history[i]   # the question, then the answer
    return None

def add_policy_turn(history, question, answer):
    # Stores one /policy exchange. The policy flag is removed before the API call.
    history.append({"role": "user", "content": question, "policy": True})
    history.append({"role": "assistant", "content": answer, "policy": True})