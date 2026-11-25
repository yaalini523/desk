# Desk

Customer-operations assistant for Meridian Supply Co. Provider: Azure AI Foundry (gpt-6.2-sol).

## Setup

    python -m venv .venv
    .venv\Scripts\activate          # Windows PowerShell; macOS/Linux: source .venv/bin/activate
    pip install -r requirements.txt
    copy .env.example .env          # then put your NEW key in .env

## Run

    python desk.py "What does a B2B distributor do?"
    python desk.py "Write a haiku about industrial valves." --temperature 0.0
    python desk.py "Write a haiku about industrial valves." --temperature 1.0
    set DESK_SIMULATE_FAILURE=429 && python desk.py "hello"   # retry test (Windows)

## Flow

run (desk.py) -> messages (messages.py) -> model call (model.py) -> parse (parse.py)

## Status

- [x] Challenge 1: one call (Day 1)
