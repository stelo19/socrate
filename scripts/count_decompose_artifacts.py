"""How often did the judge's pass-2 replies need the fix? Counts reply shapes in logs/judge_raw.jsonl.

Only looks at the shape of each scorer_decompose reply, never prints its text:
  list          a JSON array: what Ai2's parser expects, fine without the fix
  dict+list     an object holding a list (e.g. {"facets": [...]}): Ai2 handles it, the fix only reformats it
  dict-no-list  an object with no list (e.g. {"empty": true}): THE BUG, keys and values became fake facets
  not-json      not parseable JSON

Usage: python scripts/count_decompose_artifacts.py [--log logs/judge_raw.jsonl]
"""

import argparse
import json
import re
from collections import Counter

ap = argparse.ArgumentParser()
ap.add_argument("--log", default="logs/judge_raw.jsonl")
args = ap.parse_args()


def has_list(v):
    if isinstance(v, list):
        return True
    if isinstance(v, str) and v.strip().startswith("["):
        return True
    if isinstance(v, dict):
        return any(has_list(x) for x in v.values())
    return False


shapes, fixed = Counter(), Counter()
with open(args.log, encoding="utf-8") as fh:
    for line in fh:
        rec = json.loads(line)
        if rec.get("pass") != "scorer_decompose":
            continue
        raw = re.sub(r"<think>.*?</think>", "", rec.get("raw") or "", flags=re.DOTALL).strip()
        raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw).strip()
        try:
            obj = json.loads(raw) if raw else []
        except json.JSONDecodeError:
            shape = "not-json"
        else:
            if isinstance(obj, list):
                shape = "list"
            elif isinstance(obj, dict):
                shape = "dict+list" if has_list(obj) else "dict-no-list"
            else:
                shape = "not-json"
        shapes[shape] += 1
        fixed[shape] += bool(rec.get("decompose_normalized"))

total = sum(shapes.values())
print(f"scorer_decompose replies: {total}")
for shape in ["list", "dict+list", "dict-no-list", "not-json"]:
    n = shapes[shape]
    print(f"  {shape:13s} {n:5d}  ({100 * n / total:.1f}%)   rewritten by the fix: {fixed[shape]}" if total else "")
print("dict-no-list = replies that, before the fix, became fake over-scaffolding or action facets")
