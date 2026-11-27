import json
import sys
import time
from pathlib import Path

from messages import extract_messages, repair_messages
from model import call_model
from parse import parse_order

EMAILS = Path("emails")
OUTPUT = Path("output")
RESULTS = OUTPUT / "results.jsonl"
REVIEW = OUTPUT / "needs_review.jsonl"
MAX_REPAIRS = 1
PAUSE = 3  


def extract(email_text):
    # run -> messages -> model call -> parse, with one repair round
    messages = extract_messages(email_text)                 # messages
    for attempt in range(1, MAX_REPAIRS + 2):
        raw = call_model(messages)[0]                       # model call
        order, error = parse_order(raw)                     # parse
        if order is not None:
            return order, attempt
        messages = repair_messages(messages, raw, error)
    return None, MAX_REPAIRS + 1


def run_batch():
    files = sorted(EMAILS.glob("*.txt"))
    if not files:
        sys.exit("no .txt files in emails/")

    OUTPUT.mkdir(exist_ok=True)
    ok = review = 0
    with RESULTS.open("w", encoding="utf-8") as results_f, \
         REVIEW.open("w", encoding="utf-8") as review_f:
        for i, path in enumerate(files):
            if i:
                time.sleep(PAUSE)
            email_id = path.stem
            try:
                order, attempts = extract(path.read_text(encoding="utf-8"))
            except Exception as e:
                order, attempts = None, 0
                print(f"{email_id}: api error: {e}")

            if order is None:
                review_f.write(json.dumps({"email_id": email_id}) + "\n")
                review += 1
                print(f"{email_id}: needs_review")
            else:
                # Flat record: email_id plus the extracted fields, one line per email
                record = {"email_id": email_id, **order.model_dump()}
                results_f.write(json.dumps(record, ensure_ascii=False) + "\n")
                ok += 1
                print(f"{email_id}: ok (attempts={attempts})")

    print(f"\ndone: ok={ok} needs_review={review}")
    print(f"chat data: {RESULTS}")


if __name__ == "__main__":
    run_batch()