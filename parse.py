import re
from pydantic import ValidationError
from schemas import OrderRequest
# USD per 1M tokens. Fill these in from the Azure pricing page for your deployment.
# Until then the footer shows $0.
PRICE_IN = 0.0
PRICE_OUT = 0.0


def get_text(response):
    return (response.output_text or "").strip()


def get_usage(response):
    usage = response.usage
    if usage is None:
        return 0, 0
    return usage.input_tokens or 0, usage.output_tokens or 0


def estimate_cost(in_tok, out_tok):
    return (in_tok * PRICE_IN + out_tok * PRICE_OUT) / 1_000_000

def strip_fences(text):
    # Some models wrap JSON in ```json ... ``` fences. Remove them.
    return re.sub(r"^```(json)?|```$", "", text.strip()).strip()


def parse_order(raw):
    # Returns (order, None) if valid, or (None, error_text) if not.
    try:
        return OrderRequest.model_validate_json(strip_fences(raw)), None
    except ValidationError as e:
        return None, str(e)
