import argparse

from messages import build_messages
from model import MODEL, call_model
from parse import get_text, get_usage, estimate_cost


def main():
    # run -> messages -> model call -> parse
    parser = argparse.ArgumentParser(description="Desk, Meridian's ops assistant")
    parser.add_argument("question", help="the question, in quotes")
    parser.add_argument("--temperature", type=float, default=None,
                        help="optional; this model may not support it")
    args = parser.parse_args()

    messages = build_messages(args.question)                       # messages

    try:
        response, latency = call_model(messages, args.temperature)  # model call
    except Exception as e:
        print(f"Error: {e}")
        return

    answer = get_text(response)                                    # parse
    in_tok, out_tok = get_usage(response)
    cost = estimate_cost(in_tok, out_tok)

    print("\n--- DESK ANSWER ---")
    print(answer)
    print("\n--- USAGE ---")
    print(f"Model:    {MODEL}")
    print(f"Tokens:   in={in_tok}  out={out_tok}")
    print(f"Latency:  {latency:.2f}s")
    print(f"Est cost: ${cost:.6f}")


if __name__ == "__main__":
    main()
