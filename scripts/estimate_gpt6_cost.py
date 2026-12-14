"""Cost of a full TutorMoments run with an OpenAI model as tutor or judge, from measured tokens only.

For every run folder given, reads summary.json ("tokens" section: tutor, scorer = judge, taxonomy),
divides by the run's successful conversations, and prices a full run as if the OpenAI model read and
wrote as many tokens per conversation as that run did. Prints one row per run and the lowest-highest
range. No assumed values: tokens come from the runs, prices from the OpenAI pricing page.

Usage:
    python scripts/estimate_gpt6_cost.py results/gemma-4-31b-it-hf_plain_subset_100_20261204 ... \
        [--conversations 1040]

Prices (USD per 1M tokens, standard tier, developers.openai.com/api/docs/pricing, read 13 Dec 2026):
edit PRICES below if they change. The Batch API is half price and only usable for the judge
(the tutor must answer turn by turn).
"""

import argparse
import json
from pathlib import Path

PRICES = {  # model: (input, output) USD per 1M tokens
    "gpt-6.3-astra": (8.00, 40.00),
    "gpt-6.2-sol": (2.00, 10.00),
    "gpt-6-luna": (0.10, 0.50),
}
BATCH_DISCOUNT = 0.5

parser = argparse.ArgumentParser()
parser.add_argument("runs", nargs="+", help="run folders with a summary.json")
parser.add_argument("--conversations", type=int, default=520 * 2,
                    help="conversations in the run to price (default: 520 moments x 2 prompts)")
args = parser.parse_args()

rows = []
for run in args.runs:
    s = json.loads((Path(run) / "summary.json").read_text())
    n, t = s["run_counts"]["succeeded"], s["tokens"]
    per = {
        "tutor": (t["tutor"]["input_tokens"] / n, t["tutor"]["output_tokens"] / n),
        "judge": ((t["scorer"]["input_tokens"] + t["taxonomy"]["input_tokens"]) / n,
                  (t["scorer"]["output_tokens"] + t["taxonomy"]["output_tokens"]) / n),
    }
    rows.append((Path(run).name, n, per))


def cost(tokens, model):
    tin, tout = tokens
    pin, pout = PRICES[model]
    return args.conversations * (tin * pin + tout * pout) / 1e6


print(f"Full run priced: {args.conversations} conversations\n")
print("| Run | n | tutor read/wrote per conv. | judge read/wrote per conv. | "
      + " | ".join(f"{m} tutor | {m} judge" for m in PRICES) + " |")
print("|" + "---|" * (4 + 2 * len(PRICES)))
for name, n, per in rows:
    cells = [f"${cost(per['tutor'], m):,.2f} | ${cost(per['judge'], m):,.2f}" for m in PRICES]
    print(f"| {name} | {n} | {per['tutor'][0]:,.0f} / {per['tutor'][1]:,.0f} | "
          f"{per['judge'][0]:,.0f} / {per['judge'][1]:,.0f} | " + " | ".join(cells) + " |")

print("\nRange over the runs (lowest - highest):\n")
print("| Model | Tutor | Judge | Judge, Batch API |\n|---|---|---|---|")
for m in PRICES:
    tut = [cost(p["tutor"], m) for _, _, p in rows]
    jud = [cost(p["judge"], m) for _, _, p in rows]
    print(f"| {m} | ${min(tut):,.0f} - ${max(tut):,.0f} | ${min(jud):,.0f} - ${max(jud):,.0f} | "
          f"${min(jud) * (1 - BATCH_DISCOUNT):,.0f} - ${max(jud) * (1 - BATCH_DISCOUNT):,.0f} |")
