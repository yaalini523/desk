import os
import sys
import time

from dotenv import load_dotenv, find_dotenv
from openai import OpenAI, APIConnectionError, APITimeoutError

load_dotenv(find_dotenv())

API_KEY = os.getenv("AZURE_AI_API_KEY")
BASE_URL = os.getenv("AZURE_AI_BASE_URL")
MODEL = os.getenv("AZURE_AI_DEPLOYMENT", "gpt-6.2-sol")  
MAX_TRIES = 3
RETRY_CODES = (429, 500, 502, 503, 504) 

if not API_KEY or not BASE_URL:
    sys.exit("Set AZURE_AI_API_KEY and AZURE_AI_BASE_URL in .env")

client = OpenAI(api_key=API_KEY, base_url=BASE_URL)


class SimulatedRateLimit(Exception):
    status_code = 429


def call_model(messages, temperature=None):
    for attempt in range(1, MAX_TRIES + 1):
        try:
            # Test hook: DESK_SIMULATE_FAILURE=429 makes every call fail like a rate limit
            if os.getenv("DESK_SIMULATE_FAILURE") == "429":
                raise SimulatedRateLimit("simulated 429")

            # Only send temperature if the user set it. This model rejects it.
            extra = {} if temperature is None else {"temperature": temperature}

            start = time.time()
            response = client.responses.create(
                model=MODEL,  # on Azure this is the deployment name
                input=messages,
                **extra,
            )
            latency = time.time() - start
            return response, latency

        except Exception as e:
            code = getattr(e, "status_code", None)
            is_network = isinstance(e, (APIConnectionError, APITimeoutError))
            print(f"[Retry] attempt {attempt}/{MAX_TRIES} failed: {e}")
            # Stop now for errors retrying can't fix (400 bad parameter, 401 bad key, 404 wrong deployment)
            if not (code in RETRY_CODES or is_network) or attempt == MAX_TRIES:
                raise
            time.sleep(2 ** (attempt - 1))  # wait 1s, then 2s
