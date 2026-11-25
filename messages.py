from prompts import SYSTEM_PROMPT


def build_messages(question):
    # Challenge 1: system message plus one user message.
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": question},
    ]
