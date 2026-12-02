"""Compare the trained pass-3 classifier with the LLM judge on our own runs, offline.

For every run folder matching --runs, reads scores/*.json (written by
run_benchmark.py), feeds the pass-2 action facets the judge wrote to the
classifier, and compares the classifier's action label with the judge's pass-3
label. Then recomputes S and R per run with both labels (O does not change:
over-scaffolding comes from pass 2). No API calls, no conversation text read.

Usage (from the repo root, venv active):
    python scripts/clf_vs_judge.py --runs "*subset_50*" --data_path subsets/subset_50 \
        --model models/structure_clf_tfidf --out reports/clf_vs_judge_subset_50.md
"""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from structure_classifier import load_classifier  # noqa: E402

parser = argparse.ArgumentParser()
parser.add_argument("--runs", required=True, help='glob of run folders in --results, e.g. "*subset_50*"')
parser.add_argument("--results", default="results")
parser.add_argument("--data_path", required=True, help="subset folder with moments.jsonl (gold labels)")
parser.add_argument("--model", default="models/structure_clf_tfidf")
parser.add_argument("--out", default="reports/clf_vs_judge.md")
args = parser.parse_args()

gold = {}
with open(Path(args.data_path) / "moments.jsonl", encoding="utf-8") as fh:
    for line in fh:
        m = json.loads(line)
        gold[m["id"]] = m["dimension"]

clf = load_classifier(args.model)
LABELS = ["scaffolding", "rigor", "both", "neither"]


def s_r(items):
    """items: (gold, label, overscaffold) -> (S, R)."""
    sc = [(a, o) for d, a, o in items if d == "scaffolding"]
    rg = [(a, o) for d, a, o in items if d == "rigor"]
    s = sum(a in ("scaffolding", "both") and not o for a, o in sc) / len(sc) if sc else float("nan")
    r = sum(a in ("rigor", "both") and not o for a, o in rg) / len(rg) if rg else float("nan")
    return s, r


rows, confusion = [], Counter()
total = same = 0
for run in sorted(Path(args.results).glob(args.runs)):
    if not (run / "scores").is_dir() or not (run / "config.json").exists():
        continue
    cfg = json.load(open(run / "config.json", encoding="utf-8"))
    judged, facet_lists = [], []
    for f in sorted((run / "scores").glob("*.json")):
        sc = json.load(open(f, encoding="utf-8"))
        if sc["scenario_id"] not in gold:
            continue
        judged.append(sc)
        facet_lists.append([str(x) for x in sc.get("action_decomposed") or []])
    if not judged:
        continue
    # Moments without facets never reach pass 3 (Ai2 gives them a default label):
    # keep the judge's label there, exactly as a run with STRUCTURE_CLASSIFIER would.
    idx = [i for i, fl in enumerate(facet_lists) if fl]
    preds = clf.predict_labels([facet_lists[i] for i in idx]) if idx else []
    clf_label = {i: p for i, p in zip(idx, preds)}
    items_j, items_c = [], []
    n_same = 0
    for i, sc in enumerate(judged):
        g, over = gold[sc["scenario_id"]], bool(sc.get("overscaffold_decomposed"))
        j = sc.get("action_label") or "neither"
        c = clf_label.get(i, j)
        items_j.append((g, j, over))
        items_c.append((g, c, over))
        if i in clf_label:
            confusion[(j, c)] += 1
            total += 1
            same += j == c
            n_same += j == c
    sj, rj = s_r(items_j)
    sc_, rc = s_r(items_c)
    rows.append((cfg["tutor"], cfg["mode"], len(judged), len(idx), n_same, sj, sc_, rj, rc))


def f(x):
    return "–" if x != x else f"{x:.2f}"


out = Path(args.out)
out.parent.mkdir(parents=True, exist_ok=True)
lines = [
    "# Pass-3 classifier vs LLM judge on our runs",
    "",
    f"Classifier `{args.model}`; runs `{args.runs}`; gold labels from `{args.data_path}`.",
    "Same pass-2 facets for both: only the pass-3 decision differs. O is identical by construction.",
    "",
    f"Same action label: **{same}/{total}** ({100 * same / total:.1f}%)" if total else "No facets found.",
    "",
    "| Tutor | Prompt | n | with facets | same label | S judge | S clf | R judge | R clf |",
    "|---|---|---|---|---|---|---|---|---|",
]
for t, m, n, nf, ns, sj, sc_, rj, rc in sorted(rows, key=lambda r: (r[1], r[0])):
    lines.append(f"| {t} | {m} | {n} | {nf} | {ns} | {f(sj)} | {f(sc_)} | {f(rj)} | {f(rc)} |")
lines += ["", "Confusion (rows: judge, columns: classifier):", "",
          "| judge \\ clf | " + " | ".join(LABELS) + " |", "|---" * (len(LABELS) + 1) + "|"]
for j in LABELS:
    lines.append(f"| {j} | " + " | ".join(str(confusion[(j, c)]) for c in LABELS) + " |")
out.write_text("\n".join(lines) + "\n", encoding="utf-8")
print("\n".join(lines))
print(f"\nwritten: {out}")
