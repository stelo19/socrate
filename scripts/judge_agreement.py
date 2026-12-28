"""How well does a judge agree with the paper's judge? Re-judges published conversations.

Before trusting GLM or GPT-6 Luna/Sol as judge, we re-judge ~100 conversations that Ai2
published in benchmark_520 (judged there by Claude Opus 4.6) and measure agreement:
accuracy and Cohen's kappa on three yes/no decisions: did the tutor scaffold, did it
push for rigor, did it over-scaffold.

Sample: balanced between scaffolding and rigor moments, spread over all published tutor
models and both prompts, fixed seed (same conversations for every judge).
Nothing is regenerated: the tutor and student turns are the published ones.

Usage (repo root, venv active):
    python scripts/judge_agreement.py --config configs/socrate_config.yaml --n 100   # GLM judge
    python scripts/judge_agreement.py --config configs/openai_luna.yaml --n 100      # Luna judge
Output: results/judge_agreement/<judge>_<n>.csv (one row per conversation, labels only)
and a summary printed and saved as <judge>_<n>_summary.json.
"""

import argparse
import json
import os
import random
import sys
from collections import defaultdict
from pathlib import Path

REPO = "allenai/tutormoments-preview"
REVISION = "3bb0c104d65e29facffca7ba864ef10fa22d0e78"


def pick_balanced(rows, dimension_of, n, seed=0):
    """n rows, half scaffolding / half rigor, round-robin over (tutor, mode) cells."""
    rng = random.Random(seed)
    cells = defaultdict(list)
    for r in rows:
        dim = dimension_of(r)
        if dim in ("scaffolding", "rigor"):
            cells[(dim, r["tutor_model"], r["prompt_mode"])].append(r)
    for lst in cells.values():
        rng.shuffle(lst)
    picked = []
    for dim, quota in (("scaffolding", n // 2), ("rigor", n - n // 2)):
        keys = sorted(k for k in cells if k[0] == dim)
        i = 0
        while quota > 0 and any(cells[k] for k in keys):
            k = keys[i % len(keys)]
            if cells[k]:
                picked.append(cells[k].pop())
                quota -= 1
            i += 1
    return picked


def decisions(label, overscaffold):
    """(scaffolds, rigor, over) as booleans from an action label and over-scaffolding facets."""
    return (label in ("scaffolding", "both"), label in ("rigor", "both"), bool(overscaffold))


def cohen_kappa(a, b):
    n = len(a)
    if n == 0:
        return None
    po = sum(x == y for x, y in zip(a, b)) / n
    pa, pb = sum(a) / n, sum(b) / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    return None if pe == 1 else (po - pe) / (1 - pe)


def agreement(pairs):
    """pairs: list of ((s, r, o) paper, (s, r, o) new). Returns accuracy and kappa per decision."""
    out = {}
    for i, name in enumerate(("scaffolds", "rigor", "overscaffold")):
        a = [p[i] for p, _ in pairs]
        b = [q[i] for _, q in pairs]
        out[name] = {"accuracy": sum(x == y for x, y in zip(a, b)) / len(a) if a else None,
                     "kappa": cohen_kappa(a, b), "paper_yes": sum(a), "new_yes": sum(b)}
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, help="config whose scorer is the judge to test")
    parser.add_argument("--n", type=int, default=100)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--revision", default=REVISION)
    args = parser.parse_args()

    os.environ["TUTORMOMENTS_CONFIG"] = os.path.abspath(args.config)
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import run_benchmark  # noqa: F401  (gateway routing + pass-2 fix for every client)
    from datasets import load_dataset
    from tutormoments.config import scorer_spec
    from tutormoments.conversation import Transcript
    from tutormoments.moments import load_moments
    from tutormoments.scoring import score_batch

    judge = scorer_spec().model
    moments, _ = load_moments(dataset=REPO, revision=args.revision)
    by_sid = {m.id.split(":", 1)[-1]: m for m in moments}
    bench = load_dataset(REPO, "benchmark_520", revision=args.revision)["train"]
    rows = [r for r in bench if r["scenario_id"] in by_sid]
    picked = pick_balanced(rows, lambda r: by_sid[r["scenario_id"]].dimension, args.n, args.seed)
    print(f"judge under test: {judge} | conversations: {len(picked)} "
          f"({len({(r['tutor_model'], r['prompt_mode']) for r in picked})} tutor/prompt cells)")

    pairs, meta = [], []
    for r in picked:
        m = by_sid[r["scenario_id"]]
        turns = [dict(t) for t in r["exchange"]["generated_turns"]]
        last = max((c.get("turn_number", 0) or 0) for c in m.context) if m.context else 0
        for i, t in enumerate(turns, 1):
            if t.get("turn_number") is None:
                t["turn_number"] = last + i
        key = f"{m.id}@@{r['tutor_model']}@@{r['prompt_mode']}"
        pairs.append((m, Transcript(scenario_id=m.id, tutor_model=r["tutor_model"], generated_turns=turns)))
        meta.append((key, m, r))
    # score_batch keys by scenario id: judge each (tutor, mode) group separately to avoid clashes
    groups = defaultdict(list)
    for (key, m, r), pair in zip(meta, pairs):
        groups[(r["tutor_model"], r["prompt_mode"])].append((key, m, r, pair))
    results = []
    for (tutor, mode), items in sorted(groups.items()):
        new = score_batch([it[3] for it in items])
        for key, m, r, _pair in items:
            old = ((r.get("annotation") or {}).get("annotations") or [{}])[0]
            nd = new[m.id].to_dict()
            results.append({
                "scenario_id": m.id, "tutor_model": tutor, "prompt_mode": mode, "gold": m.dimension,
                "paper_label": old.get("action_label"), "new_label": nd.get("action_label"),
                "paper_over": bool(old.get("overscaffold_decomposed")), "new_over": bool(nd.get("overscaffold_decomposed")),
            })

    agr = agreement([(decisions(x["paper_label"], x["paper_over"]), decisions(x["new_label"], x["new_over"]))
                     for x in results])
    out_dir = Path("results/judge_agreement")
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = out_dir / f"{judge}_{len(results)}"
    import csv
    with open(f"{stem}.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(results[0]))
        w.writeheader()
        w.writerows(results)
    summary = {"judge": judge, "reference_judge": "paper (benchmark_520 annotations)", "n": len(results),
               "seed": args.seed, "revision": args.revision, "agreement": agr}
    Path(f"{stem}_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n{'decision':<14} {'accuracy':>9} {'kappa':>7}   yes: paper / {judge}")
    for name, v in agr.items():
        k = "  -  " if v["kappa"] is None else f"{v['kappa']:.2f}"
        print(f"{name:<14} {v['accuracy']:>9.2f} {k:>7}   {v['paper_yes']} / {v['new_yes']}")
    print(f"\nsaved {stem}.csv and {stem}_summary.json")


if __name__ == "__main__":
    main()
