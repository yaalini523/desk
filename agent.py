# agent.py - Challenges 6 and 7, kept as separate functions.
#   answer_once: Challenge 6. One round: ask, run the tools asked for, answer. No loop.
#   agent_loop:  Challenge 7. Repeat until the model answers, with limits.
import time

from model import MODEL, client
from prompts import SYSTEM_PROMPT
from tools import execute_tool, tool_definitions

AGENT_PROMPT = (SYSTEM_PROMPT +
    " Use the tools to look up facts. Never guess order, stock, price or policy details."
    " If a tool returns an error, say so and do not invent a result.")

MAX_STEPS = 6            # Challenge 7: stop after this many model calls
TIMEOUT_SECONDS = 120    # Challenge 7: stop if the run takes longer than this
REPEAT_LIMIT = 3         # Challenge 7: stop if the same call repeats this many times
TOKEN_BUDGET = 60000     # Challenge 7: stop if total tokens pass this


# ---------- shared helpers ----------

def start_items(question):
    return [{"role": "system", "content": AGENT_PROMPT},
            {"role": "user", "content": question}]


def ask_model(items):
    # One request with the tool list. Returns the response.
    return client.responses.create(model=MODEL, input=items, tools=tool_definitions())


def tool_calls_in(response):
    return [o for o in response.output if o.type == "function_call"]


def run_tool_calls(response, items, started):
    # Keep what the model asked for, run each tool, and add each result to items.
    # Returns the list of (name, arguments) that were run.
    items += list(response.output)
    ran = []
    for c in tool_calls_in(response):
        print(f"  [tool] {c.name}({c.arguments})")
        result, _ = execute_tool(c.name, c.arguments, started)
        items.append({"type": "function_call_output", "call_id": c.call_id, "output": result})
        ran.append((c.name, c.arguments))
    return ran


def tokens_of(response):
    usage = response.usage
    return (usage.input_tokens + usage.output_tokens) if usage else 0


def stop_report(reason, calls, tokens, started):
    # Says why the loop stopped and what it did, instead of failing silently.
    lines = [f"Stopped: {reason}. No final answer was produced.",
             f"Used: {len(calls)} tool call(s), tokens={tokens}, "
             f"time={time.time() - started:.1f}s"]
    if calls:
        lines.append("Tool calls made:")
        lines += [f"  {n}. {name}({args})" for n, (name, args) in enumerate(calls, start=1)]
    return "\n".join(lines)


# ---------- Challenge 6: one round, no loop ----------

def answer_once(question):
    # Step 1: ask. If the model answers directly, we are done.
    items = start_items(question)
    first = ask_model(items)
    if not tool_calls_in(first):
        return first.output_text

    # Step 2: run the tools it asked for, send the results back, ask for the answer.
    run_tool_calls(first, items, time.time())
    final = ask_model(items)

    # Step 3: one round is the limit. If it still wants a tool, say so.
    if tool_calls_in(final):
        return ("One round was not enough. The model still needs more tool calls, "
                "which /agent handles.")
    return final.output_text


# ---------- Challenge 7: the loop, with limits ----------

def agent_loop(question):
    items = start_items(question)
    calls = []      # every (tool, arguments) made, in order
    seen = {}       # how many times each (tool, arguments) pair was made
    tokens = 0
    started = time.time()

    for step in range(1, MAX_STEPS + 1):
        if time.time() - started > TIMEOUT_SECONDS:
            return stop_report(f"time limit of {TIMEOUT_SECONDS}s reached", calls, tokens, started)

        print(items)
        response = ask_model(items)
        tokens += tokens_of(response)

        # The model is finished when it stops asking for tools.
        if not tool_calls_in(response):
            print(f"[step {step}] finished. tokens={tokens}, time={time.time() - started:.1f}s")
            return response.output_text

        # Repeat check, before running anything.
        for c in tool_calls_in(response):
            key = (c.name, c.arguments)
            seen[key] = seen.get(key, 0) + 1
            if seen[key] >= REPEAT_LIMIT:
                return stop_report(f"{c.name} repeated {REPEAT_LIMIT} times with the same "
                                   f"arguments", calls, tokens, started)

        print(f"[step {step}]")
        calls += run_tool_calls(response, items, started)

        if tokens > TOKEN_BUDGET:
            return stop_report(f"token budget of {TOKEN_BUDGET} reached", calls, tokens, started)
    print(items)
    return stop_report(f"step limit of {MAX_STEPS} reached", calls, tokens, started)