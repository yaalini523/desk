# agent.py - the MCP client and the agent loop.
# Tools are loaded on demand, results are paginated, context is compacted,
# and a scratchpad and customer memory carry state across steps.
import json
import os
import time
from contextlib import AsyncExitStack
from pathlib import Path
from uuid import uuid4

import tiktoken
from dotenv import load_dotenv, find_dotenv
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from mcp.client.streamable_http import streamablehttp_client

from model import create_agent_response          # retry wrapper lives in model.py
from prompts import AGENT_PROMPT

load_dotenv(find_dotenv())

CONFIG_FILE = "mcp_servers.json"
MAX_STEPS = 6
TIMEOUT_SECONDS = 300
REPEAT_LIMIT = 3
TOKEN_BUDGET = 60000
MAX_RESULT_CHARS = 4000            # results longer than this are saved to a file
MAX_FOUND_TOOLS = 4                # how many tools find_tools returns at most
COMPACT_ESTIMATE_TOKENS = 12000
SCRATCHPAD_FILE = Path("scratchpad.md")
SCRATCHPAD_LIMIT = 4000
TOOL_RESULTS_DIR = Path("tool-results")
METRICS_DIR = Path("metrics")

WRITE_TOOLS = {
    "draft_email",
    "write_customer_memory",
    "update_customer_memory",
    "write_file",
    "edit_file",
    "create_directory",
    "move_file",
    "delete_file",
}

TOKENIZER = tiktoken.get_encoding("cl100k_base")

FIND_TOOLS_DEF = {
    "type": "function",
    "name": "find_tools",
    "description": (
        "Search the list of available tools by words describing the task, such as "
        "'order status', 'stock', 'policy', 'file', 'email'. Returns the names and "
        "descriptions of matching tools. Call this first when you need a tool that is "
        "not listed."
    ),
    "parameters": {
        "type": "object",
        "properties": {"query": {"type": "string"}},
        "required": ["query"],
        "additionalProperties": False,
    },
}

INTERNAL_TOOL_DEFS = [
    {
        "type": "function",
        "name": "read_scratchpad",
        "description": "Read the scratchpad with the goal, decisions, progress and open items.",
        "parameters": {"type": "object", "properties": {}, "additionalProperties": False},
    },
    {
        "type": "function",
        "name": "update_scratchpad",
        "description": "Replace the scratchpad with an updated version. Keep it short: "
                       "goal, decisions, progress, open items and IDs.",
        "parameters": {
            "type": "object",
            "properties": {"content": {"type": "string"}},
            "required": ["content"],
            "additionalProperties": False,
        },
    },
    {
        "type": "function",
        "name": "read_tool_result",
        "description": "Read one page of a saved tool result, by its handle.",
        "parameters": {
            "type": "object",
            "properties": {
                "handle": {"type": "string"},
                "offset": {"type": "integer"},
                "length": {"type": "integer"},
            },
            "required": ["handle"],
            "additionalProperties": False,
        },
    },
]


# ---------- servers and tools ----------

def load_servers():
    with open(CONFIG_FILE, encoding="utf-8") as f:
        return json.load(f)["mcpServers"]


async def connect(stack, cfg):
    # Open a connection to one server: HTTP if it has a url, otherwise stdio.
    if "url" in cfg:
        token = os.getenv(cfg.get("token_env", ""), "")
        headers = {"Authorization": f"Bearer {token}"}
        read, write, _ = await stack.enter_async_context(
            streamablehttp_client(cfg["url"], headers=headers))
    else:
        params = StdioServerParameters(command=cfg["command"], args=cfg.get("args", []))
        read, write = await stack.enter_async_context(stdio_client(params))
    session = await stack.enter_async_context(ClientSession(read, write))
    await session.initialize()
    return session


async def discover_tools(sessions):
    # Build the full catalogue from every server. Nothing is sent to the model here.
    catalogue, owner = {}, {}
    for name, session in sessions.items():
        listed = await session.list_tools()
        for t in listed.tools:
            catalogue[t.name] = {"type": "function", "name": t.name,
                                 "description": t.description or "",
                                 "parameters": t.inputSchema}
            owner[t.name] = session
            print(f"  [discovered] {t.name} from {name}")
    return catalogue, owner


def find_in_catalogue(catalogue, query):
    # Name matches count 3 points, description matches count 1 point.
    words = [w for w in query.lower().split() if len(w) > 2]
    scored = []
    for name, tool in catalogue.items():
        name_text = name.lower()
        desc_text = tool["description"].lower()
        score = sum(3 for w in words if w in name_text) + sum(1 for w in words if w in desc_text)
        if score:
            scored.append((score, name))
    scored.sort(reverse=True)
    return [catalogue[name] for _, name in scored[:MAX_FOUND_TOOLS]]


# ---------- scratchpad ----------

def read_scratchpad():
    if not SCRATCHPAD_FILE.exists():
        return ""
    return SCRATCHPAD_FILE.read_text(encoding="utf-8")


def update_scratchpad(content):
    content = content.rstrip() + "\n"
    if len(content) > SCRATCHPAD_LIMIT:
        return (f"Not saved: scratchpad is limited to {SCRATCHPAD_LIMIT} characters. "
                "Shorten it and try again.")
    SCRATCHPAD_FILE.write_text(content, encoding="utf-8")
    return f"Saved scratchpad to {SCRATCHPAD_FILE}"


def clear_scratchpad():
    # Called at the start of each new /agent task, so notes do not bleed between jobs.
    if SCRATCHPAD_FILE.exists():
        SCRATCHPAD_FILE.unlink()


# ---------- tool results: save large ones, read them in pages ----------

def save_tool_result(run_id, name, text):
    TOOL_RESULTS_DIR.mkdir(exist_ok=True)
    safe_name = "".join(c if c.isalnum() or c in "-_" else "_" for c in name)
    handle = f"{run_id}-{safe_name}-{uuid4().hex[:8]}.txt"
    (TOOL_RESULTS_DIR / handle).write_text(text, encoding="utf-8")
    return handle


def read_tool_result(handle, offset=0, length=MAX_RESULT_CHARS):
    if not handle or Path(handle).name != handle:
        return json.dumps({"ok": False, "error": "invalid tool-result handle"})
    path = TOOL_RESULTS_DIR / handle
    if not path.exists():
        return json.dumps({"ok": False, "error": "tool-result handle not found"})
    text = path.read_text(encoding="utf-8")
    offset = max(0, int(offset))
    length = max(1, min(int(length), MAX_RESULT_CHARS))
    page = text[offset:offset + length]
    return json.dumps({
        "ok": True, "handle": handle, "offset": offset, "length": len(page),
        "total": len(text), "has_more": offset + len(page) < len(text), "data": page,
    }, ensure_ascii=False)


async def call_tool(owner, name, arguments, read_only=False, run_id=None):
    # Run one tool call. Internal tools run here; server tools go to their server.
    if name == "read_scratchpad":
        return json.dumps({"ok": True, "data": read_scratchpad()})
    if name == "update_scratchpad":
        return json.dumps({"ok": True,
                           "data": update_scratchpad(arguments.get("content", ""))})
    if name == "read_tool_result":
        return read_tool_result(arguments.get("handle", ""),
                                arguments.get("offset", 0),
                                arguments.get("length", MAX_RESULT_CHARS))
    if read_only and name in WRITE_TOOLS:
        print("    -> denied (read-only)")
        return json.dumps({"ok": False, "error_type": "permission",
                           "message": f"Tool '{name}' is blocked in --read-only mode."})
    if name not in owner:
        return json.dumps({"ok": False, "error_type": "validation",
                           "message": f"unknown tool {name}"})

    result = await owner[name].call_tool(name, arguments)
    text = "".join(c.text for c in result.content if hasattr(c, "text"))
    status = "error" if result.isError else "ok"
    print(f"    -> {status} ({len(text)} chars)")
    
    if len(text) <= MAX_RESULT_CHARS:
        return text
    handle = save_tool_result(run_id or uuid4().hex, name, text)
    return json.dumps({
        "ok": status == "ok", "truncated": True, "handle": handle,
        "summary": text[:1200].rstrip(), "total_chars": len(text),
        "hint": "Call read_tool_result with this handle to read the full result in pages.",
    }, ensure_ascii=False)


def tool_failed(result):
    # True when a tool result is a JSON object with "ok": false.
    # Plain-text results (some servers return text) are treated as success.
    try:
        data = json.loads(result)
    except (TypeError, ValueError):
        return False
    return isinstance(data, dict) and data.get("ok") is False


def stop_report(reason, calls, tokens, started):
    lines = [f"Stopped: {reason}. No final answer was produced.",
             f"Used: {len(calls)} tool call(s), tokens={tokens}, "
             f"time={time.time() - started:.1f}s"]
    if calls:
        lines.append("Tool calls made:")
        lines += [f"  {n}. {name}({args})" for n, (name, args) in enumerate(calls, start=1)]
    return "\n".join(lines)


# ---------- context measurement ----------

def as_dict(item):
    if isinstance(item, dict):
        return item
    if hasattr(item, "model_dump"):
        return item.model_dump(mode="json", exclude_none=True)
    return {"text": str(item)}


def count_tokens(value):
    text = json.dumps(value, ensure_ascii=False, default=str)
    return len(TOKENIZER.encode(text))


def measure_context(items, tool_definitions):
    groups = {"system": [], "history": [], "tool_results": []}
    for item in items:
        item = as_dict(item)
        if item.get("role") in ("system", "developer"):
            groups["system"].append(item)
        elif item.get("type") == "function_call_output":
            groups["tool_results"].append(item)
        else:
            groups["history"].append(item)

    counts = {name: count_tokens(values) if values else 0
              for name, values in groups.items()}
    counts["tools"] = count_tokens(tool_definitions) if tool_definitions else 0
    counts["total"] = sum(counts.values())
    return counts


def show_context(step, counts):
    print(f"\n[Context estimate — step {step}]")
    print(f"  System prompt:    {counts['system']:,}")
    print(f"  Tool definitions: {counts['tools']:,}")
    print(f"  History:          {counts['history']:,}")
    print(f"  Tool results:     {counts['tool_results']:,}")
    print(f"  Total:            {counts['total']:,} tokens")


def save_context_usage(run_id, step, counts, usage):
    METRICS_DIR.mkdir(exist_ok=True)
    details = getattr(usage, "input_tokens_details", None) if usage else None
    cached = getattr(details, "cached_tokens", 0) if details else 0
    record = {
        "run_id": run_id,
        "step": step,
        "estimated_tokens": counts,
        "actual_input_tokens": usage.input_tokens if usage else None,
        "actual_output_tokens": usage.output_tokens if usage else None,
        "cached_tokens": cached,
    }
    with (METRICS_DIR / "context_usage.jsonl").open("a", encoding="utf-8") as file:
        file.write(json.dumps(record) + "\n")


# ---------- context hygiene: stale results and compaction ----------

def clear_stale_tool_results(items, keep=4):
    # Keep the newest few tool results in full. Older ones are replaced with a marker.
    positions = [i for i, item in enumerate(items)
                 if as_dict(item).get("type") == "function_call_output"]
    for i in positions[:-keep]:
        item = as_dict(items[i])
        item["output"] = "[stale tool result cleared; use the scratchpad or read_tool_result]"
        items[i] = item


def compact_history(items, question, calls):
    # Summarise the run so far. The system message stays identical on every step,
    # so the cached prefix holds. The scratchpad and the calls already made are
    # sent as user messages.
    transcript = []
    for item in items:
        value = as_dict(item)
        role = value.get("role")
        if role:
            transcript.append(f"{role}: {value.get('content', '')}")
        elif value.get("type") == "function_call":
            transcript.append(f"tool_call: {value.get('name')}({value.get('arguments')})")
        elif value.get("type") == "function_call_output":
            transcript.append(f"tool_result: {str(value.get('output', ''))[:3000]}")

    prompt = ("Summarise this agent run for context compaction. Use only facts stated in "
              "tool results or in the user's messages. Preserve the original goal, decisions "
              "made, open items, exact IDs, customer facts, tool outcomes and constraints. "
              "List any tool errors exactly as they were returned. Do not add facts from memory "
              "or from earlier runs, and do not invent names, numbers, dates or file lists. "
              "If something is missing, say it is missing. Keep it under 700 words.")
    response = create_agent_response([
        {"role": "system", "content": prompt},
        {"role": "user", "content": "Original task:\n" + question +
         "\n\nRun transcript:\n" + "\n".join(transcript[-50:])},
    ])
    summary = response.output_text.strip() or "Context compacted. Check the scratchpad."
    done = "\n".join(f"- {name}({args})" for name, args in calls) or "none"

    out = [{"role": "system", "content": AGENT_PROMPT}]
    scratchpad = read_scratchpad()
    if scratchpad:
        out.append({"role": "user", "content": "Current scratchpad:\n" + scratchpad})
    out += [
        {"role": "user", "content": "Compacted context summary:\n" + summary},
        {"role": "user", "content": "Tool calls already made (do not repeat them):\n" + done},
        {"role": "user", "content": "Continue the original task: " + question},
    ]
    return out


# ---------- the loop ----------

async def agent_loop(question, catalogue, owner, max_steps, prior=None, read_only=False):
    run_id = uuid4().hex
    items = [{"role": "system", "content": AGENT_PROMPT}]
    scratchpad = read_scratchpad()
    if scratchpad:
        items.append({"role": "user", "content": "Current scratchpad:\n" + scratchpad})
    if isinstance(prior, list):
        items.extend(prior)
    elif prior:
        items.append({"role": "user", "content": "Earlier in this conversation:\n" + prior})
    items.append({"role": "user", "content": question})

    loaded = {}                      # tools the model has asked for so far
    calls, seen, tokens = [], {}, 0
    started = time.time()

    for step in range(1, max_steps + 1):
        if time.time() - started > TIMEOUT_SECONDS:
            return stop_report(f"time limit of {TIMEOUT_SECONDS}s reached", calls, tokens, started)

        definitions = [FIND_TOOLS_DEF] + INTERNAL_TOOL_DEFS + list(loaded.values())
        counts = measure_context(items, definitions)
        show_context(step, counts)

        response = create_agent_response(items, tools=definitions)
        if response.usage:
            tokens += response.usage.input_tokens + response.usage.output_tokens
            print(f"[Actual usage] input={response.usage.input_tokens:,}, "
                  f"output={response.usage.output_tokens:,}")
            details = getattr(response.usage, "input_tokens_details", None)
            cached = getattr(details, "cached_tokens", 0) if details else 0
            if cached:
                print(f"[Prompt cache] cached={cached:,} input tokens")
        save_context_usage(run_id, step, counts, response.usage)

        requested = [o for o in response.output if o.type == "function_call"]
        if not requested:
            print(f"[step {step}] finished. tokens={tokens}, time={time.time() - started:.1f}s")
            return response.output_text

        items += list(response.output)
        for c in requested:
            key = (c.name, c.arguments)
            seen[key] = seen.get(key, 0) + 1
            if seen[key] >= REPEAT_LIMIT:
                return stop_report(f"{c.name} repeated {REPEAT_LIMIT} times with the same "
                                   f"arguments", calls, tokens, started)

            print(f"[step {step}] {c.name}({c.arguments})")
            calls.append((c.name, c.arguments))

            # Malformed JSON from the model goes back to the model as a validation error.
            try:
                args = json.loads(c.arguments)
            except json.JSONDecodeError as e:
                print("    -> validation error (bad JSON arguments)")
                result = json.dumps({"ok": False, "error_type": "validation",
                                     "message": f"arguments were not valid JSON: {e}"})
                items.append({"type": "function_call_output", "call_id": c.call_id,
                              "output": result})
                continue

            if c.name == "find_tools":
                found = find_in_catalogue(catalogue, args.get("query", ""))
                for tool in found:
                    loaded[tool["name"]] = tool
                print(f"    -> loaded {[t['name'] for t in found]}")
                result = json.dumps({"ok": True, "data": [
                    {"name": t["name"], "description": t["description"]} for t in found
                ] or "no matching tools"})
            else:
                result = await call_tool(owner, c.name, args,
                                         read_only=read_only, run_id=run_id)
                # A failed tool stops the run: the model must not guess the missing result.
                if tool_failed(result):
                    print("[stop] tool error; stopping without a final answer")
                    return (f"Tool {c.name} failed: {result[:300]}\n"
                            "Stopped without a final answer.")

            items.append({"type": "function_call_output", "call_id": c.call_id, "output": result})

        clear_stale_tool_results(items)
        counts = measure_context(items, definitions)
        if counts["total"] >= COMPACT_ESTIMATE_TOKENS:
            print("[Compaction] Context threshold reached; summarising older activity.")
            items = compact_history(items, question, calls)
            clear_stale_tool_results(items)

        if tokens > TOKEN_BUDGET:
            return stop_report(f"token budget of {TOKEN_BUDGET} reached", calls, tokens, started)

    return stop_report(f"step limit of {max_steps} reached", calls, tokens, started)


async def run_agent(question, max_steps=MAX_STEPS, prior=None, read_only=False):
    async with AsyncExitStack() as stack:
        sessions = {}
        for name, cfg in load_servers().items():
            sessions[name] = await connect(stack, cfg)
            print(f"[connected] {name}")

        catalogue, owner = await discover_tools(sessions)
        return await agent_loop(question, catalogue, owner, max_steps,
                                prior=prior, read_only=read_only)