import argparse
import asyncio
import json
import re
import traceback
from pathlib import Path

import psycopg

from agent import MAX_STEPS, clear_scratchpad, run_agent
from config import SEARCH_MODE, TOP_K, USE_FILTER
from messages import (add_policy_turn, add_turn, build_messages, data_count,
                      load_session, new_history, save_session, set_data,
                      valid_name, window)
from model import call_model
from parse import estimate_cost
from prompts import RAG_PROMPT, REWRITE_PROMPT
from search import hybrid_search

# Starter words and references that mean "this depends on the previous turn".
# Bare "it" and "that" are left out, because they match too many ordinary sentences.
FOLLOW_UP = re.compile(
    r"^(what about|how about|and |what if|for |and for|what else|same)\b"
    r"|\b(its|this order|that order|those|them|second one|first one|previous)\b",
    re.IGNORECASE,
)

RESUME_ID = None


def show_piece(piece):
    print(piece, end="", flush=True)


def recent_turns(history):
    # Conversation turns only. Pinned NDJSON data is excluded.
    return [m for m in history if not m.get("pinned")]


# ---------- structured data (from --data) ----------

def read_ndjson(path):
    p = Path(path)
    if not p.exists():
        print(f"File not found: {path}")
        return None
    lines = []
    for n, raw in enumerate(p.read_text(encoding="utf-8").splitlines(), start=1):
        if not raw.strip():
            continue
        try:
            lines.append(json.dumps(json.loads(raw), ensure_ascii=False))
        except json.JSONDecodeError as e:
            print(f"  skipped line {n}: {e}")
    return lines


def load_data(history, path):
    lines = read_ndjson(path)
    if lines is None:
        return
    if not lines:
        print(f"no valid records in {path}. Data unchanged.")
        return
    set_data(history, lines)
    print(f"loaded {len(lines)} records from {path}")


# ---------- follow-up handling (one place, used by every path) ----------

def rewrite(question, history):
    # One short model call. Uses the last two exchanges.
    turns = recent_turns(history)[-4:]
    transcript = "\n".join(f"{m['role']}: {m['content'][:800]}" for m in turns)
    text, *_ = call_model([
        {"role": "system", "content": REWRITE_PROMPT},
        {"role": "user",
         "content": f"Conversation so far:\n{transcript}\n\nFollow-up: {question}"},
    ])
    return text.strip() or question


def standalone(line, history):
    # Returns the question to search or ask with. The original line is stored separately.
    if FOLLOW_UP.search(line) and recent_turns(history):
        question = rewrite(line, history)
        if question != line:
            print(f"rewritten as: {question}\n")
        return question
    return line


# ---------- policy search (/policy) ----------

def ask_policy(question, original, history):
    try:
        rows = hybrid_search(question, TOP_K, USE_FILTER, SEARCH_MODE)
    except psycopg.errors.UndefinedTable:
        print("No policy data yet. Run: python ingest.py")
        return
    except psycopg.OperationalError as e:
        print(f"Cannot reach the database: {e}")
        return

    print(f"retrieved (best first, mode={SEARCH_MODE}, filter={'on' if USE_FILTER else 'off'}):")
    for rank, (cid, text) in enumerate(rows, start=1):
        print(f"  {rank}. {cid:<26} {text[:50]!r}")
    print()

    context = "\n\n".join(f"[{cid}]\n{text}" for cid, text in rows)
    messages = [
        {"role": "system", "content": RAG_PROMPT},
        {"role": "user", "content": f"Context excerpts:\n\n{context}\n\nQuestion: {question}"},
    ]
    text, in_tok, out_tok, latency, stop = call_model(messages, on_text=show_piece)
    print()
    print(f"[policy answer | stop={stop} in={in_tok} out={out_tok} latency={latency:.2f}s]")
    add_policy_turn(history, original, text)


# ---------- agent path (/tools and /agent share this) ----------

def run_agent_turn(line, history, max_steps, mode, keep_scratchpad=False):
    global RESUME_ID
    if not keep_scratchpad and not RESUME_ID:
        clear_scratchpad()          # each new task starts clean; resumes keep scratchpad
    prior = window(recent_turns(history))
    question = standalone(line, history)
    add_turn(history, "user", line)
    try:
        reply = asyncio.run(run_agent(question, max_steps=max_steps, prior=prior,
                                      mode=mode, resume_id=RESUME_ID))
        RESUME_ID = None            # the resume applies only to the first run
        print(reply)
        add_turn(history, "assistant", reply)
    except BaseException as e:
        history.pop()               # remove only the user turn added above
        traceback.print_exc()
        print(f"Error: {e}")


# ---------- chat ----------

def print_history(history):
    print("--- ROLES SENT TO THE MODEL ---")
    print(f"{'system':>9}: (Desk system prompt)")
    for m in history:
        if m.get("pinned"):
            print(f"{m['role']:>9}: [order data, {len(m.get('lines', []))} records, pinned]")
        else:
            print(f"{m['role']:>9}: {m['content'][:70]}")
    print(f"messages in memory: {len(history)}")


def main():
    global RESUME_ID
    parser = argparse.ArgumentParser(description="Desk, Meridian's ops assistant")
    parser.add_argument("--data", help="NDJSON file of order records, for example output/results.jsonl")
    parser.add_argument(
        "--mode",
        choices=("read-only", "ask-on-write", "auto"),
        default="ask-on-write",
        help="permission mode for /tools and /agent",
    )
    parser.add_argument("--read-only", action="store_true",
                        help="shorthand for --mode read-only")
    parser.add_argument("--resume", help="session id of an interrupted /agent run to continue")
    args = parser.parse_args()

    mode = "read-only" if args.read_only else args.mode
    RESUME_ID = args.resume
    history = new_history()
    running_total = 0
    if args.data:
        load_data(history, args.data)

    print(f"Desk chat [mode={mode}]. Commands: /policy <q>  /tools <q>  /agent <q>  "
          "/show  /reset  /save <name>  /load <name>  /exit")
    if RESUME_ID:
        print(f"Resume queued for session {RESUME_ID}. Type: /agent continue")

    while True:
        try:
            line = input("you> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not line:
            continue

        if line == "/exit":
            break
        if line == "/show":
            print_history(history)
            continue
        if line == "/reset":
            history[:] = [m for m in history if m.get("pinned")]
            running_total = 0
            print("conversation cleared (pinned data is still loaded)")
            continue
        if line.startswith("/save "):
            name = line[6:].strip()
            if not valid_name(name):
                print("use letters, digits, - and _ only")
                continue
            path = save_session(history, name)
            print(f"saved {len(history)} messages to {path}")
            continue
        if line.startswith("/load "):
            name = line[6:].strip()
            loaded = load_session(name) if valid_name(name) else None
            if loaded is None:
                print("no such session")
            else:
                history = loaded
                print(f"loaded {len(history)} messages, {data_count(history)} data records")
            continue
        if line.startswith("/policy "):
            original = line[8:].strip()
            if not original:
                continue
            try:
                ask_policy(standalone(original, history), original, history)
            except Exception as e:
                print(f"Error: {e}")
            continue
        if line.startswith("/tools "):
            text = line[7:].strip()
            if text:
                run_agent_turn(text, history, max_steps=2, mode=mode)
            continue
        if line.startswith("/agent "):
            text = line[7:].strip()
            if not text:
                continue
            keep = text.lower().startswith("continue")   # "continue ..." keeps the scratchpad
            run_agent_turn(text, history, max_steps=MAX_STEPS, mode=mode,
                           keep_scratchpad=keep)
            continue

        # Normal question: store the user turn, call the model, store the reply
        add_turn(history, "user", line)
        print("desk> ", end="", flush=True)
        try:
            text, in_tok, out_tok, latency, stop = call_model(
                build_messages(history), on_text=show_piece)
        except Exception as e:
            history.pop()
            print(f"\nError: {e}. Your message was not added. Try again.")
            continue

        print()
        add_turn(history, "assistant", text)
        running_total += in_tok + out_tok
        print(f"[stop={stop} in={in_tok} out={out_tok} latency={latency:.2f}s | "
              f"running total={running_total} tokens | messages in memory={len(history)} | "
              f"data records={data_count(history)} | est_cost=${estimate_cost(in_tok, out_tok):.6f}]")
        if stop.startswith("incomplete"):
            print("The answer was cut off. Ask Desk to continue, or ask a shorter question.")


if __name__ == "__main__":
    main()