# evaluate_retrieval.py - scores the policy search against the golden set
# Usage:
#   python evaluate_retrieval.py vector --mode vector --k 1
#   python evaluate_retrieval.py hybrid --mode hybrid --filter --k 1
import argparse
import json
from pathlib import Path

from search import hybrid_search

GOLDEN = Path("evals/golden.json")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("label", help="name for this run")
    parser.add_argument("--mode", choices=["vector", "keyword", "hybrid"], default="hybrid")
    parser.add_argument("--filter", action="store_true", help="apply the effective-date filter")
    parser.add_argument("--k", type=int, default=5, help="how many results to check")
    args = parser.parse_args()

    golden = json.loads(GOLDEN.read_text(encoding="utf-8"))
    recall_total = rr_total = 0.0
    scored = skipped = 0

    print(f"\n=== {args.label} (mode={args.mode}, filter={'on' if args.filter else 'off'}, "
          f"recall@{args.k}, MRR) ===")
    for item in golden:
        question, relevant = item["question"], item["relevant"]
        if not relevant:
            skipped += 1
            continue

        top = [cid for cid, _ in hybrid_search(question, args.k, args.filter, args.mode)]

        found = [cid for cid in relevant if cid in top]
        recall = len(found) / len(relevant)
        ranks = [top.index(cid) + 1 for cid in relevant if cid in top]
        rr = 1 / min(ranks) if ranks else 0.0

        recall_total += recall
        rr_total += rr
        scored += 1

        status = "OK  " if recall == 1.0 else ("PART" if recall > 0 else "MISS")
        print(f"{status} rr={rr:.2f}  {question}")
        if recall < 1.0:
            print(f"       expected: {relevant}")
            print(f"       got:      {top}")

    print(f"\nrecall@{args.k}={recall_total / scored:.2f}  MRR={rr_total / scored:.2f}  "
          f"scored={scored}  skipped={skipped}")


if __name__ == "__main__":
    main()