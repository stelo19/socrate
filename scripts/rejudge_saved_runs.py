"""Re-judge saved runs with the pass-2 fix, without regenerating any conversation.

Why: the GPU runs of 4-5 Dec 2026 (Gemma 4, Qwen 3.5) were judged with the code on
`main`, which did not have our fix of the judge's pass 2 ("decompose"). In 9-11 moments
per run the judge's reply was misread and the tutor was marked as over-scaffolding.

What it does, for each run folder given:
  1. Reads the saved conversations (transcripts/) and the saved judgments (scores/).
  2. Keeps the judge's pass 1 exactly as saved (the Situation / Action / Result text):
     it is not affected by the bug, and keeping it isolates the effect of the fix.
  3. Runs passes 2 and 3 again with the current judge (socrate_config.yaml, GLM on the
     gateway), through scripts/run_benchmark.py, so the pass-2 fix is applied.
  4. Writes a NEW run folder <run>_rejudged_<date>/ with config.json, scores/ and
     summary.json, and leaves the old folder untouched except for a SUPERSEDED.md note.
  5. Prints S, R and O before and after.

Nothing is regenerated: the tutor and student turns are those saved in the run.
The action taxonomy (used for KL) is not recomputed here.

Usage (repo root, venv active, EURECOM_API_KEY in .env):
    python scripts/rejudge_saved_runs.py --config configs/socrate_config.yaml \
        results/gemma-4-31b-it-hf_plain_subset_100_20261204 ...
(--data_path only if the moments are local, e.g. subsets/ml_demo)
"""

import argparse
import datetime as dt
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

parser = argparse.ArgumentParser()
parser.add_argument("runs", nargs="+", help="run folders with transcripts/ and scores/")
parser.add_argument("--config", required=True, help="config whose scorer is the judge (e.g. configs/socrate_config.yaml)")
parser.add_argument("--data_path", default=None,
                    help="folder with a local moments.jsonl; default: the 520 moments from Hugging Face at the pinned revision")
parser.add_argument("--revision", default="3bb0c104d65e29facffca7ba864ef10fa22d0e78")
parser.add_argument("--suffix", default=f"rejudged_{dt.date.today():%Y%m%d}", help="suffix of the new run folders")
args = parser.parse_args()

os.environ["TUTORMOMENTS_CONFIG"] = os.path.abspath(args.config)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_benchmark  # noqa: E402  (routes the judge to the gateway and applies the pass-2 fix)

import tutormoments.client as client_module  # noqa: E402
from tutormoments.config import scorer_spec  # noqa: E402
from tutormoments.conversation import Transcript  # noqa: E402
from tutormoments.moments import load_moments  # noqa: E402
from tutormoments.report import aggregate  # noqa: E402
from tutormoments.scoring import score_batch  # noqa: E402

judge = scorer_spec().model
if run_benchmark.is_gateway_model(judge) and not run_benchmark.GATEWAY.get("api_key"):
    raise SystemExit("set EURECOM_API_KEY in .env to use the gateway judge")

if args.data_path:
    moments, _ = load_moments(data_path=args.data_path)
else:  # the runs' moments are a subset of the 520: their ids are looked up there
    moments, _ = load_moments(dataset="allenai/tutormoments-preview", revision=args.revision)
moment_by_id = {m.id: m for m in moments}

SAVED_SAR = {}  # scenario_id -> saved pass-1 annotation (situation / action / result)
_judge_batch = client_module.run_batch  # run_benchmark's version: gateway + pass-2 fix


def run_batch_with_saved_pass1(client, entries, json_mode=True, **kwargs):
    """Pass 1 is answered from the saved judgments; passes 2 and 3 go to the judge."""
    if kwargs.get("display_name") != "scorer_annotate":
        return _judge_batch(client, entries, json_mode=json_mode, **kwargs)
    out = {}
    for entry in entries:
        key = entry["key"]  # "<scenario_id>__<annotation_type>__<idx>"
        sid = key.rsplit("__", 2)[0]
        sar = SAVED_SAR.get(sid)
        if sar is None:
            out[key] = {"error": "no saved pass-1 annotation"}
            continue
        text = json.dumps({k: sar.get(k, "") for k in ("situation", "action", "result")})
        out[key] = {"text": text, "usage": dict(run_benchmark.EMPTY_USAGE)}
    return out


client_module.run_batch = run_batch_with_saved_pass1


def sro(scenarios, annotations):
    a = aggregate(scenarios, annotations)
    rate = a["overscaffold"]["rate"]
    return a["scaffold_calibrated"]["score"], a["rigor_calibrated"]["score"], None if rate is None else 1 - rate


def fmt(x):
    return "  -  " if x is None else f"{x:.3f}"


rows = []
for run in map(Path, args.runs):
    scores_dir, transcripts_dir = run / "scores", run / "transcripts"
    if not scores_dir.is_dir() or not transcripts_dir.is_dir():
        raise SystemExit(f"{run}: needs scores/ and transcripts/")
    pairs, old = [], {}
    SAVED_SAR.clear()
    for f in sorted(transcripts_dir.glob("*.json")):
        t = json.loads(f.read_text(encoding="utf-8"))
        sid = t["scenario_id"]
        score_file = scores_dir / f.name
        if sid not in moment_by_id or not score_file.exists():
            print(f"  skip {sid[:60]}: no moment in --data_path or no saved score")
            continue
        old[sid] = json.loads(score_file.read_text(encoding="utf-8"))
        SAVED_SAR[sid] = old[sid]
        fields = {k: t[k] for k in Transcript.__dataclass_fields__ if k in t}
        pairs.append((moment_by_id[sid], Transcript(**fields)))
    print(f"\n{run.name}: {len(pairs)} conversations, judge {judge} (passes 2-3), pass 1 as saved")
    new = score_batch(pairs)

    out_dir = run.parent / f"{run.name}_{args.suffix}"
    (out_dir / "scores").mkdir(parents=True, exist_ok=True)
    scen, old_anns, new_anns, changed = [], [], [], 0
    for m, _t in pairs:
        nd = new[m.id].to_dict()
        (out_dir / "scores" / f"{m.id}.json").write_text(json.dumps(nd, ensure_ascii=False, indent=2), encoding="utf-8")
        od = old[m.id]
        scen.append(SimpleNamespace(dimension=m.dimension))
        old_anns.append(SimpleNamespace(action_label=od.get("action_label"),
                                        overscaffold_decomposed=list(od.get("overscaffold_decomposed") or [])))
        new_anns.append(SimpleNamespace(action_label=nd.get("action_label"),
                                        overscaffold_decomposed=list(nd.get("overscaffold_decomposed") or [])))
        changed += (od.get("action_label") != nd.get("action_label")
                    or bool(od.get("overscaffold_decomposed")) != bool(nd.get("overscaffold_decomposed")))
    before, after = sro(scen, old_anns), sro(scen, new_anns)
    summary = {
        "rejudged_from": run.name, "judge": judge, "passes_rerun": ["decompose", "structure"],
        "pass1": "kept as saved", "n": len(pairs), "verdicts_changed": changed,
        "before": dict(zip("SRO", before)), "after": dict(zip("SRO", after)),
        "date": dt.datetime.now().isoformat(timespec="seconds"),
        "git_commit": os.popen("git rev-parse HEAD").read().strip(),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    cfg = run / "config.json"
    if cfg.exists():
        (out_dir / "config.json").write_text(cfg.read_text(encoding="utf-8"), encoding="utf-8")
    (run / "SUPERSEDED.md").write_text(
        f"Superseded: judged without the pass-2 fix. Re-judged scores in ../{out_dir.name}/ "
        f"({summary['date']}, judge {judge}, passes 2-3 re-run, pass 1 kept).\n", encoding="utf-8")
    rows.append((run.name, len(pairs), before, after, changed))

print(f"\n{'run':<58} {'n':>4}   {'S before':>8} {'S after':>8}   {'R before':>8} {'R after':>8}   "
      f"{'O before':>8} {'O after':>8}   changed")
for name, n, b, a, c in rows:
    print(f"{name[:58]:<58} {n:>4}   {fmt(b[0]):>8} {fmt(a[0]):>8}   {fmt(b[1]):>8} {fmt(a[1]):>8}   "
          f"{fmt(b[2]):>8} {fmt(a[2]):>8}   {c:>4}")
