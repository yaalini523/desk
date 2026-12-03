# agent.py - the MCP client and the agent loop with the Challenge 10 harness:
# permissions, hooks, Docker sandbox, folder skills, AGENTS.md, and session resume.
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

from harness import (
    EventLog,
    last_step,
    original_question,
    rebuild_calls,
    rebuild_context_state,
    rebuild_items,
    rebuild_loaded_tools,
)
from hooks import HookManager, RunContext
from model import create_agent_response
from permissions import ask_user_approval, evaluate_permission
from prompts import AGENT_PROMPT
from sandbox import run_python_sandbox
from skills import load_skill, skills_index_prompt

load_dotenv(find_dotenv())

CONFIG_FILE = "mcp_servers.json"
AGENTS_MD_FILE = Path("AGENTS.md")
MAX_STEPS = 12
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

TOKENIZER = tiktoken.get_encoding("cl100k_base")

INTERNAL_TOOLS = {"find_tools", "load_skill", "read_scratchpad", "update_scratchpad",
                  "read_tool_result", "run_python", "verify_draft"}

FIND_TOOLS_DEF = {
    "type": "function",
    "name": "find_tools",
    "description": (
        "Search the list of available tools by words describing the task, such as "
        "'order status', 'stock', 'policy', 'file', 'email', 'cancel', 'refund'. "
        "Returns the names and descriptions of matching tools. Call this first when "
        "you need a tool that is not listed."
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
        "description": "Read one page of a large tool result that Desk saved earlier. "
                       "The handle is the 'handle' field from that earlier result, "
                       "which looks like '<run_id>-<tool>-<hex>.txt'. Never pass a call_id.",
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
    {
        "type": "function",
        "name": "load_skill",
        "description": "Load the full instructions for a named skill from the skills index.",
        "parameters": {
            "type": "object",
            "properties": {"name": {"type": "string"}},
            "required": ["name"],
            "additionalProperties": False,
        },
    },
    {
        "type": "function",
        "name": "run_python",
        "description": "Run Python code inside an isolated Docker sandbox (no network, /workspace only).",
        "parameters": {
            "type": "object",
            "properties": {
                "code": {"type": "string"},
                "timeout": {"type": "integer"},
            },
            "required": ["code"],
            "additionalProperties": False,
        },
    },
    {
        "type": "function",
        "name": "verify_draft",
        "description": "Self-verification check: confirms a drafted email references a real order ID verified in this run.",
        "parameters": {
            "type": "object",
            "properties": {
                "order_id": {"type": "string"},
                "email_body": {"type": "string"},
            },
            "required": ["order_id", "email_body"],
            "additionalProperties": False,
        },
    },
]


# ---------- system prompt (AGENTS.md + one-line skill index) ----------

def build_system_prompt():
    parts = [AGENT_PROMPT]
    if AGENTS_MD_FILE.exists():
        rules = AGENTS_MD_FILE.read_text(encoding="utf-8").strip()
        if rules:
            parts.append("Project instructions (AGENTS.md):\n" + rules)
    skills_idx = skills_index_prompt()
    if skills_idx:
        parts.append(skills_idx)
    return "\n\n".join(parts)


# ---------- servers and tools ----------

def load_servers():
    with open(CONFIG_FILE, encoding="utf-8") as f:
        return json.load(f)["mcpServers"]


async def connect(stack, cfg):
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


async def call_tool(owner, name, arguments, mode="ask-on-write",
                    run_id=None, ctx=None, hooks=None):
    # 1. Permission evaluation
    decision, reason = evaluate_permission(name, arguments, mode)

    # 2. Pre-tool hooks (audit log, argument modification, or blocking)
    if hooks and ctx:
        hook_action, arguments, hook_reason = hooks.run_pre_tool(ctx, name, arguments, decision)
        if hook_action == "block":
            print(f"    -> blocked by hook ({hook_reason})")
            return json.dumps({"ok": False, "error_type": "hook_blocked",
                               "message": hook_reason})

    # 3. Enforce deny / ask permission decisions
    if decision == "deny":
        print(f"    -> denied ({reason})")
        return json.dumps({"ok": False, "error_type": "permission",
                           "message": reason})

    if decision == "ask":
        if not ask_user_approval(name, arguments, reason):
            print("    -> denied by user")
            return json.dumps({
                "ok": False,
                "error_type": "permission",
                "message": f"User declined approval for '{name}': {reason}",
            })

    # 4. Execute internal or MCP tool
    t0 = time.time()
    if name == "read_scratchpad":
        output = json.dumps({"ok": True, "data": read_scratchpad()})
    elif name == "update_scratchpad":
        output = json.dumps({"ok": True,
                             "data": update_scratchpad(arguments.get("content", ""))})
    elif name == "read_tool_result":
        output = read_tool_result(arguments.get("handle", ""),
                                  arguments.get("offset", 0),
                                  arguments.get("length", MAX_RESULT_CHARS))
    elif name == "load_skill":
        output = load_skill(arguments.get("name", ""))
    elif name == "run_python":
        output = run_python_sandbox(arguments.get("code", ""),
                                    arguments.get("timeout", 15))
    elif name == "verify_draft":
        oid = str(arguments.get("order_id", "")).upper()
        body = arguments.get("email_body", "")
        in_orders = ctx is not None and oid in ctx.verified_orders
        in_body = bool(oid) and oid in body.upper()
        ok = in_orders and in_body
        output = json.dumps({
            "ok": ok,
            "error_type": None if ok else "verification",
            "order_verified": in_orders,
            "order_in_body": in_body,
            "message": "Draft verified." if ok else
                       f"Order {oid} was not verified via get_order or is missing from email_body.",
        })
    elif name not in owner:
        output = json.dumps({"ok": False, "error_type": "validation",
                             "message": f"unknown tool {name}"})
    else:
        result = await owner[name].call_tool(name, arguments)
        text = "".join(c.text for c in result.content if hasattr(c, "text"))
        status = "error" if result.isError else "ok"
        print(f"    -> {status} ({len(text)} chars)")

        if result.isError:
            output = json.dumps({
                "ok": False,
                "error_type": "tool_error",
                "message": text[:MAX_RESULT_CHARS],
            }, ensure_ascii=False)
        elif len(text) <= MAX_RESULT_CHARS:
            output = text
        else:
            handle = save_tool_result(run_id or uuid4().hex, name, text)
            output = json.dumps({
                "ok": True, "truncated": True, "handle": handle,
                "summary": text[:1200].rstrip(), "total_chars": len(text),
                "hint": "Call read_tool_result with this handle to read the full result in pages.",
            }, ensure_ascii=False)

    # 5. Post-tool hooks (audit log + verified order/draft tracking)
    duration_ms = int((time.time() - t0) * 1000)
    if hooks and ctx:
        output = hooks.run_post_tool(ctx, name, arguments, output, duration_ms)
    return output


def should_hard_stop(name, result):
    # Only failures from external MCP tools stop the run. Internal tool errors
    # (bad handle, unknown skill, sandbox exit code, failed verification) go back
    # to the model so it can correct itself.
    if name in INTERNAL_TOOLS:
        return False
    try:
        data = json.loads(result)
    except (TypeError, ValueError):
        return False
    if not (isinstance(data, dict) and data.get("ok") is False):
        return False
    return data.get("error_type") not in ("permission", "hook_blocked", "validation", "not_found")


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
    positions = [i for i, item in enumerate(items)
                 if as_dict(item).get("type") == "function_call_output"]
    for i in positions[:-keep]:
        item = as_dict(items[i])
        item["output"] = "[stale tool result cleared; use the scratchpad or read_tool_result]"
        items[i] = item


def compact_history(items, question, calls, system_prompt):
    # Keeps system_prompt identical across steps so the prompt cache prefix holds.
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

    out = [{"role": "system", "content": system_prompt}]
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

async def agent_loop(question, catalogue, owner, max_steps, prior=None,
                     mode="ask-on-write", read_only=False, log=None,
                     resume_items=None, start_step=1, resume_loaded=None,
                     resume_calls=None, resume_events=None):
    if read_only:
        mode = "read-only"

    run_id = log.run_id if log else uuid4().hex
    system_prompt = build_system_prompt()
    ctx = RunContext(run_id=run_id, mode=mode, question=question)
    hooks = HookManager()

    if resume_events:
        rebuild_context_state(resume_events, ctx)

    if resume_items is not None:
        items = resume_items
    else:
        items = [{"role": "system", "content": system_prompt}]
        if log:
            log.append("system", content=system_prompt)

        scratchpad = read_scratchpad()
        if scratchpad:
            sp_msg = {"role": "user", "content": "Current scratchpad:\n" + scratchpad}
            items.append(sp_msg)
            if log:
                log.append("prior", items=[sp_msg])

        if isinstance(prior, list) and prior:
            items.extend(prior)
            if log:
                log.append("prior", items=prior)
        elif prior:
            prior_msg = {"role": "user", "content": "Earlier in this conversation:\n" + prior}
            items.append(prior_msg)
            if log:
                log.append("prior", items=[prior_msg])

        items.append({"role": "user", "content": question})
        if log:
            log.append("user", content=question)

    loaded = dict(resume_loaded or {})
    calls = list(resume_calls or [])
    seen, tokens = {}, 0
    started = time.time()

    for step in range(start_step, max_steps + 1):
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
            stop_action, stop_reason = hooks.run_on_stop(ctx, response.output_text)
            if stop_action == "block":
                print(f"[on_stop blocked] {stop_reason}")
                items.append({"role": "assistant", "content": response.output_text})
                items.append({"role": "user", "content": stop_reason})
                if log:
                    log.append("assistant", content=response.output_text)
                    log.append("user", content=stop_reason)
                continue

            if log:
                log.append("final", text=response.output_text)
            print(f"[step {step}] finished. tokens={tokens}, time={time.time() - started:.1f}s")
            return response.output_text

        items += list(response.output)
        if log:
            log.append("model_output", step=step,
                       items=[as_dict(o) for o in response.output])

        for c in requested:
            key = (c.name, c.arguments)
            seen[key] = seen.get(key, 0) + 1
            if seen[key] >= REPEAT_LIMIT:
                return stop_report(f"{c.name} repeated {REPEAT_LIMIT} times with the same "
                                   f"arguments", calls, tokens, started)

            print(f"[step {step}] {c.name}({c.arguments})")
            calls.append((c.name, c.arguments))
            if log:
                log.append("tool_requested", step=step, call_id=c.call_id,
                           name=c.name, arguments=c.arguments)

            try:
                args = json.loads(c.arguments)
            except json.JSONDecodeError as e:
                print("    -> validation error (bad JSON arguments)")
                result = json.dumps({"ok": False, "error_type": "validation",
                                     "message": f"arguments were not valid JSON: {e}"})
                items.append({"type": "function_call_output", "call_id": c.call_id,
                              "output": result})
                if log:
                    log.append("tool_result", call_id=c.call_id, output=result)
                continue

            if c.name == "find_tools":
                found = find_in_catalogue(catalogue, args.get("query", ""))
                for tool in found:
                    loaded[tool["name"]] = tool
                if log and found:
                    log.append("tools_loaded", names=[t["name"] for t in found])
                print(f"    -> loaded {[t['name'] for t in found]}")
                result = json.dumps({"ok": True, "data": [
                    {"name": t["name"], "description": t["description"]} for t in found
                ] or "no matching tools"})
            else:
                result = await call_tool(
                    owner, c.name, args,
                    mode=mode, run_id=run_id, ctx=ctx, hooks=hooks,
                )
                if should_hard_stop(c.name, result):
                    print("[stop] tool error; stopping without a final answer")
                    if log:
                        log.append("tool_result", call_id=c.call_id, output=result)
                    return (f"Tool {c.name} failed: {result[:300]}\n"
                            "Stopped without a final answer.")

            items.append({"type": "function_call_output", "call_id": c.call_id, "output": result})
            if log:
                log.append("tool_result", call_id=c.call_id, output=result)

        clear_stale_tool_results(items)
        counts = measure_context(items, definitions)
        if counts["total"] >= COMPACT_ESTIMATE_TOKENS:
            print("[Compaction] Context threshold reached; summarising older activity.")
            items = compact_history(items, question, calls, system_prompt)
            clear_stale_tool_results(items)
            if log:
                log.append("compacted", items=[as_dict(i) for i in items])

        if tokens > TOKEN_BUDGET:
            return stop_report(f"token budget of {TOKEN_BUDGET} reached", calls, tokens, started)

    return stop_report(f"step limit of {max_steps} reached", calls, tokens, started)


async def run_agent(question, max_steps=MAX_STEPS, prior=None,
                    mode="ask-on-write", read_only=False, resume_id=None):
    if read_only:
        mode = "read-only"

    async with AsyncExitStack() as stack:
        sessions = {}
        for name, cfg in load_servers().items():
            sessions[name] = await connect(stack, cfg)
            print(f"[connected] {name}")
        catalogue, owner = await discover_tools(sessions)

        if resume_id:
            log = EventLog(resume_id)
            events = log.read_all()
            if not events:
                return f"No session named {resume_id}."
            if any(e["kind"] == "final" for e in events):
                return "This session already finished. Its answer is in the log."
            print(f"[resume] {resume_id}: {len(events)} events replayed")
            return await agent_loop(
                original_question(events, fallback=question),
                catalogue,
                owner,
                max_steps,
                mode=mode,
                log=log,
                resume_items=rebuild_items(events),
                start_step=last_step(events) + 1,
                resume_loaded=rebuild_loaded_tools(events, catalogue),
                resume_calls=rebuild_calls(events),
                resume_events=events,
            )

        log = EventLog(uuid4().hex)
        print(f"[session] {log.run_id}")
        return await agent_loop(
            question, catalogue, owner, max_steps,
            prior=prior, mode=mode, log=log,
        )