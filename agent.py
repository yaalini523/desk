# agent.py - the agent is an MCP client. Its tools come from the MCP servers listed
# in mcp_servers.json (stdio for a local server, HTTP for a remote one).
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

from model import MODEL, client
from prompts import AGENT_PROMPT

load_dotenv(find_dotenv())

CONFIG_FILE = "mcp_servers.json"
MAX_STEPS = 6            # the full loop limit
TIMEOUT_SECONDS = 120
REPEAT_LIMIT = 3
TOKEN_BUDGET = 60000
MAX_RESULT_CHARS = 4000

WRITE_TOOLS = {
    "draft_email",
    "write_file",
    "edit_file",
    "create_directory",
    "move_file",
    "delete_file",
}

TOKENIZER = tiktoken.get_encoding("cl100k_base")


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
    # Ask every server which tools it has. Returns the list for the model,
    # and a map from tool name to the session that owns it.
    tools, owner = [], {}
    for name, session in sessions.items():
        listed = await session.list_tools()
        for t in listed.tools:
            tools.append({"type": "function", "name": t.name,
                          "description": t.description or "",
                          "parameters": t.inputSchema})
            owner[t.name] = session
            print(f"  [discovered] {t.name} from {name}")
    return tools, owner


async def call_tool(owner, name, arguments, read_only=False):
    # Send one tool call to the server that owns it.
    if read_only and name in WRITE_TOOLS:
        print(f"    -> denied (read-only)")
        return json.dumps({
            "ok": False,
            "error_type": "permission",
            "message": f"Tool '{name}' is blocked in --read-only mode.",
        })
    if name not in owner:
        return json.dumps({"ok": False, "error_type": "validation",
                           "message": f"unknown tool {name}"})
    result = await owner[name].call_tool(name, arguments)
    text = "".join(c.text for c in result.content if hasattr(c, "text"))
    status = "error" if result.isError else "ok"
    print(f"    -> {status} ({len(text)} chars)")
    return text[:MAX_RESULT_CHARS]


def stop_report(reason, calls, tokens, started):
    # Returns the report. desk.py prints it, so nothing is printed here.
    lines = [f"Stopped: {reason}. No final answer was produced.",
             f"Used: {len(calls)} tool call(s), tokens={tokens}, time={time.time() - started:.1f}s"]
    if calls:
        lines.append("Tool calls made:")
        lines += [f"  {n}. {name}({args})" for n, (name, args) in enumerate(calls, start=1)]
    return "\n".join(lines)

# ---------- context measurement (the budget meter) ----------

def as_dict(item):
    # Conversation items can be dictionaries or SDK response objects.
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
    folder = Path("metrics")
    folder.mkdir(exist_ok=True)
    record = {
        "run_id": run_id,
        "step": step,
        "estimated_tokens": counts,
        "actual_input_tokens": usage.input_tokens if usage else None,
        "actual_output_tokens": usage.output_tokens if usage else None,
    }
    with (folder / "context_usage.jsonl").open("a", encoding="utf-8") as file:
        file.write(json.dumps(record) + "\n")


# ---------- the loop ----------

async def agent_loop(question, tools, owner, max_steps, prior=None, read_only=False):
    run_id = uuid4().hex
    items = [{"role": "system", "content": AGENT_PROMPT}]
    if isinstance(prior, list):
        items.extend(prior)
    elif prior:
        items.append({"role": "user", "content": "Earlier in this conversation:\n" + prior})
    items.append({"role": "user", "content": question})

    calls, seen, tokens = [], {}, 0
    started = time.time()

    for step in range(1, max_steps + 1):
        if time.time() - started > TIMEOUT_SECONDS:
            return stop_report(f"time limit of {TIMEOUT_SECONDS}s reached", calls, tokens, started)

        counts = measure_context(items, tools)
        show_context(step, counts)

        response = client.responses.create(model=MODEL, input=items, tools=tools)
        if response.usage:
            tokens += response.usage.input_tokens + response.usage.output_tokens
            print(f"[Actual usage] input={response.usage.input_tokens:,}, "
                  f"output={response.usage.output_tokens:,}")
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
            result = await call_tool(owner, c.name, json.loads(c.arguments), read_only=read_only)
            items.append({"type": "function_call_output", "call_id": c.call_id, "output": result})

        if tokens > TOKEN_BUDGET:
            return stop_report(f"token budget of {TOKEN_BUDGET} reached", calls, tokens, started)

    return stop_report(f"step limit of {max_steps} reached", calls, tokens, started)


async def run_agent(question, max_steps=MAX_STEPS, prior=None, read_only=False):
    # Connect to every server in the config, discover its tools, then run the loop.
    # AsyncExitStack closes every connection when the run ends.
    async with AsyncExitStack() as stack:
        sessions = {}
        for name, cfg in load_servers().items():
            sessions[name] = await connect(stack, cfg)
            print(f"[connected] {name}")

        tools, owner = await discover_tools(sessions)
        return await agent_loop(question, tools, owner, max_steps, prior=prior, read_only=read_only)