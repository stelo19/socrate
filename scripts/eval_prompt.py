"""Run one tutor prompt version on the fixed development moments and log the result.

Part of the prompt-development process (docs/ai_usage/PROMPT_CHANGELOG.md):
every prompt version is a file prompts/tutor/<mode>.txt; this script runs it with
scripts/run_benchmark.py on the development set and appends one row to
docs/ai_usage/prompt_runs.csv (prompt hash, tutor, judge, date, commit, moments,
S/R/O, tokens, cost). The next version is decided on those rows.

Usage (repo root, venv active):
    python scripts/eval_prompt.py --mode scaffolding_rigor_plus --tutor glm
    python scripts/eval_prompt.py --mode scaffolding_rigor_plus --tutor gpt-6-luna-none --config configs/openai_luna.yaml
Defaults: --data_path subsets/subset_50 (development set: moments already seen), --config configs/socrate_config.yaml.
If a run with the same id already exists today, run_benchmark resumes it.
"""

import argparse
import csv
import datetime as dt
import hashlib
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LOG = ROOT / "docs" / "ai_usage" / "prompt_runs.csv"
FIELDS = ["date", "mode", "prompt_sha256", "tutor", "judge", "student", "data_path", "n_moments",
          "S", "R", "O", "total_tokens", "cost_usd", "run_id", "git_commit", "note"]


def prompt_file(mode):
    for folder in (ROOT / "prompts" / "tutor", ROOT / "tutormoments" / "src" / "tutormoments" / "prompts" / "tutor"):
        f = folder / f"{mode}.txt"
        if f.exists():
            return f
    raise SystemExit(f"no prompt file for mode {mode!r}")


def row_from_summary(run_dir, mode, sha, data_path, commit, note):
    s = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    c = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    rate = (s.get("overscaffold") or {}).get("rate")
    return {
        "date": (c.get("created_at") or dt.date.today().isoformat())[:10], "mode": mode, "prompt_sha256": sha,
        "tutor": c.get("tutor"), "judge": (c.get("scorer") or {}).get("model"),
        "student": (c.get("student") or {}).get("model"), "data_path": data_path,
        "n_moments": (s.get("run_counts") or {}).get("succeeded"),
        "S": (s.get("scaffold_calibrated") or {}).get("score"),
        "R": (s.get("rigor_calibrated") or {}).get("score"),
        "O": None if rate is None else round(1 - rate, 4),
        "total_tokens": ((s.get("tokens") or {}).get("total") or {}).get("total_tokens"),
        "cost_usd": (s.get("cost") or {}).get("run_billed_cost_estimate_usd"),
        "run_id": run_dir.name, "git_commit": ((c.get("reproducibility") or {}).get("git_commit") or commit)[:7],
        "note": note,
    }


def append(row):
    new = not LOG.exists()
    LOG.parent.mkdir(parents=True, exist_ok=True)
    with open(LOG, "a", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        if new:
            w.writeheader()
        w.writerow(row)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, help="prompt version = file name in prompts/tutor/ without .txt")
    ap.add_argument("--tutor", required=True)
    ap.add_argument("--config", default="configs/socrate_config.yaml")
    ap.add_argument("--data_path", default="subsets/subset_50")
    ap.add_argument("--concurrency", default="2")
    ap.add_argument("--note", default="")
    ap.add_argument("--log-only", metavar="RUN_DIR", help="do not run: only log an existing run folder")
    args = ap.parse_args()

    sha = hashlib.sha256(prompt_file(args.mode).read_bytes()).hexdigest()
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, cwd=ROOT).stdout.strip()
    if args.log_only:
        run_dir = Path(args.log_only)
    else:
        cmd = [sys.executable, str(ROOT / "scripts" / "run_benchmark.py"), "run", "--config", args.config,
               "--tutors", args.tutor, "--modes", args.mode, "--data_path", args.data_path,
               "--concurrency", args.concurrency]
        print("running:", " ".join(cmd))
        subprocess.run(cmd, check=True, cwd=ROOT)
        label = Path(args.data_path).name
        candidates = sorted((ROOT / "results").glob(f"{args.tutor}_{args.mode}_{label}_*"), key=lambda p: p.stat().st_mtime)
        if not candidates:
            raise SystemExit("run finished but its results folder was not found")
        run_dir = candidates[-1]
    row = row_from_summary(run_dir, args.mode, sha, args.data_path, commit, args.note)
    append(row)
    print(f"logged {run_dir.name}: S={row['S']} R={row['R']} O={row['O']} cost={row['cost_usd']} -> {LOG.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
