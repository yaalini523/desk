import argparse
import json
from pathlib import Path

from messages import (add_turn, build_messages, data_count, load_session,
                      new_history, save_session, set_data, valid_name)
from model import MODEL, call_model
from parse import estimate_cost


def show_piece(piece):
    print(piece, end="", flush=True)


def read_ndjson(path):
    # Returns one JSON string per valid line. Bad lines are reported and skipped.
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
    # Replaces the pinned data with the records from an NDJSON file.
    lines = read_ndjson(path)
    if lines is None:
        return
    if not lines:
        print(f"no valid records in {path}. Data unchanged.")
        return
    set_data(history, lines)
    print(f"loaded {len(lines)} records from {path}")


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
    parser.add_argument("--data", help="NDJSON file to load when the chat starts, "
                                       "for example output/results.jsonl")
    args = parser.parse_args()

    history = new_history()
    running_total = 0
    if args.data:
        load_data(history, args.data)

    print("Desk chat. Commands: /show  /reset  /save <name>  /load <name>  /exit")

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
            # Clears the conversation but keeps the pinned data.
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

        # 1. Build user message
        add_turn(history, "user", line)

        # 2. Call the model. The pinned data is already in history.
        print("desk> ", end="", flush=True)
        try:
            text, in_tok, out_tok, latency, stop = call_model(
                build_messages(history), on_text=show_piece)
        except Exception as e:
            history.pop()
            print(f"\nError: {e}. Your message was not added. Try again.")
            continue

        # 3. Store the reply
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