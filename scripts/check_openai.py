"""Check the OpenAI key without printing it: which GPT-6 models it can use, and one tiny call.

Reads OPENAI_API_KEY from .env (never prints it, never logs it).
  1. Lists the models visible to the key whose id contains "gpt-6".
  2. Sends one short request to the model given (default gpt-6-luna) with reasoning off
     and prints the reply, the tokens used and the cost at OpenAI's list price.

Usage (repo root, venv active):
    python scripts/check_openai.py                 # gpt-6-luna
    python scripts/check_openai.py --model gpt-6-sol
"""

import argparse
import os
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI

PRICES = {"gpt-6-luna": (0.10, 0.50), "gpt-6-sol": (2.00, 10.00), "gpt-6.3-astra": (8.00, 40.00)}  # USD / 1M tokens, 13 Dec 2026

parser = argparse.ArgumentParser()
parser.add_argument("--model", default="gpt-6-luna")
args = parser.parse_args()

load_dotenv(Path(__file__).resolve().parents[1] / ".env")
key = os.getenv("OPENAI_API_KEY")
if not key:
    raise SystemExit("OPENAI_API_KEY is not set in .env")
print(f"key loaded from .env ({len(key)} characters, not shown)")

client = OpenAI(api_key=key)
ids = sorted(m.id for m in client.models.list() if "gpt-6" in m.id)
print("GPT-6 models visible to this key:", ", ".join(ids) or "none")
if args.model not in ids:
    print(f"warning: {args.model} is not in the list above")

resp = client.chat.completions.create(
    model=args.model,
    messages=[{"role": "user", "content": "Reply with exactly: ok"}],
    reasoning_effort="none",
)
u = resp.usage
print(f"reply from {resp.model}: {resp.choices[0].message.content!r}")
print(f"tokens: {u.prompt_tokens} in, {u.completion_tokens} out")
if args.model in PRICES:
    pin, pout = PRICES[args.model]
    print(f"cost of this call: ${(u.prompt_tokens * pin + u.completion_tokens * pout) / 1e6:.6f}")
