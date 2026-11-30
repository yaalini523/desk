import argparse
import json
import re
from pathlib import Path

import psycopg

from agent import agent_loop, answer_once
from config import SEARCH_MODE, TOP_K, USE_FILTER
from messages import (add_policy_turn, add_turn, build_messages, data_count,
                      last_policy_turn, load_session, new_history, save_session,
                      set_data, valid_name)
from model import call_model
from parse import estimate_cost
from prompts import RAG_PROMPT, REWRITE_PROMPT
from search import hybrid_search
from agent import agent_loop, answer_once

FOLLOW_UP = re.compile(r"^(what about|how about|and |what if|for |and for|what else|same)\b",
                       re.IGNORECASE)


def show_piece(piece):
    print(piece, end="", flush=True)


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


# ---------- policy search (/policy) ----------

def rewrite(question, history):
    prev = last_policy_turn(history)
    if prev is None:
        return question
    q_msg, a_msg = prev
    messages = [
        {"role": "system", "content": REWRITE_PROMPT},
        {"role": "user", "content":
            f"Previous question: {q_msg['content']}\n"
            f"Previous answer: {a_msg['content']}\n"
            f"Follow-up: {question}"},
    ]
    text, *_ = call_model(messages)
    return text.strip()


def ask_policy(question, history):
    if FOLLOW_UP.search(question) and last_policy_turn(history):
        question = rewrite(question, history)
        print(f"rewritten as: {question}\n")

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
    try:
        text, in_tok, out_tok, latency, stop = call_model(messages, on_text=show_piece)
    except Exception as e:
        print(f"\nError: {e}")
        return
    print()
    print(f"[policy answer | stop={stop} in={in_tok} out={out_tok} latency={latency:.2f}s]")
    add_policy_turn(history, question, text)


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
    parser = argparse.ArgumentParser(description="Desk, Meridian's ops assistant")
    parser.add_argument("--data", help="NDJSON file of order records, for example output/results.jsonl")
    args = parser.parse_args()

    history = new_history()
    running_total = 0
    if args.data:
        load_data(history, args.data)

    print("Desk chat. Commands: /policy <q>  /tools <q>  /agent <q>  "
          "/show  /reset  /save <name>  /load <name>  /exit")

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
        if line.startswith("/policy "):
            ask_policy(line[8:].strip(), history)
            continue
        if line.startswith("/tools "):
            try:
                print(answer_once(line[7:].strip()))
            except Exception as e:
                print(f"Error: {e}")
            continue
        if line.startswith("/agent "):
            try:
                print(agent_loop(line[7:].strip()))
            except Exception as e:
                print(f"Error: {e}")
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

        # Normal question: build user message, call the model, store the reply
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