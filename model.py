import os
import sys
import time

from dotenv import load_dotenv, find_dotenv
from openai import OpenAI, APIConnectionError, APITimeoutError

load_dotenv(find_dotenv())

API_KEY = os.getenv("OPENROUTER_API_KEY")
BASE_URL = os.getenv("OPENROUTER_BASE_URL")
MODEL = os.getenv("OPENROUTER_MODEL")                        
PROVIDER = "openrouter" if "openrouter" in BASE_URL else "azure"
# API_KEY = os.getenv("AZURE_AI_API_KEY")
# BASE_URL = os.getenv("AZURE_AI_BASE_URL")
# MODEL = os.getenv("AZURE_AI_DEPLOYMENT")
MAX_TRIES = 3
RETRY_CODES = (429, 500, 502, 503, 504)  # errors that can succeed on a later try

if not API_KEY or not BASE_URL:
    sys.exit("Set OPENROUTER_API_KEY and OPENROUTER_BASE_URL in .env")

client = OpenAI(api_key=API_KEY, base_url=BASE_URL)


class SimulatedRateLimit(Exception):
    status_code = 429


def create_agent_response(messages, tools=None):
    """Create a non-streaming agent response with retryable provider failures."""
    for attempt in range(1, MAX_TRIES + 1):
        try:
            if os.getenv("DESK_SIMULATE_FAILURE") == "429":
                raise SimulatedRateLimit("simulated 429")

            kwargs = {"model": MODEL, "input": messages}
            if tools is not None:
                kwargs["tools"] = tools
            return client.responses.create(**kwargs)
        except Exception as e:
            code = getattr(e, "status_code", None)
            is_network = isinstance(e, (APIConnectionError, APITimeoutError))
            print(f"[Retry] agent call attempt {attempt}/{MAX_TRIES} failed: {e}")
            if (code not in RETRY_CODES and not is_network) or attempt == MAX_TRIES:
                raise
            time.sleep(2 ** (attempt - 1))


def call_model(messages, on_text=None):
    """Stream the reply and return what the model said and why it stopped.

    Returns (text, input_tokens, output_tokens, latency_seconds, stop_reason).
    stop_reason is "completed" when the model finished (like end_turn),
    or "incomplete (reason)" when it was cut off.
    """
    for attempt in range(1, MAX_TRIES + 1):
        try:
            if os.getenv("DESK_SIMULATE_FAILURE") == "429":
                raise SimulatedRateLimit("simulated 429")

            start = time.time()
            stream = client.responses.create(model=MODEL, input=messages, stream=True)
            break
        except Exception as e:
            code = getattr(e, "status_code", None)
            is_network = isinstance(e, (APIConnectionError, APITimeoutError))
            print(f"[Retry] attempt {attempt}/{MAX_TRIES} failed: {e}")
            # Stop now for errors retrying can't fix (400, 401, 404)
            if not (code in RETRY_CODES or is_network) or attempt == MAX_TRIES:
                raise
            time.sleep(2 ** (attempt - 1))  # wait 1s, then 2s

    text_parts = []
    in_tok = out_tok = 0
    stop = "unknown"
    for event in stream:
        if event.type == "response.output_text.delta":
            text_parts.append(event.delta)
            if on_text:
                on_text(event.delta)
        elif event.type in ("response.completed", "response.incomplete"):
            r = event.response
            stop = r.status or "unknown"
            if r.incomplete_details and r.incomplete_details.reason:
                stop = f"{stop} ({r.incomplete_details.reason})"
            if r.usage:
                in_tok = r.usage.input_tokens or 0
                out_tok = r.usage.output_tokens or 0

    latency = time.time() - start
    return "".join(text_parts), in_tok, out_tok, latency, stop