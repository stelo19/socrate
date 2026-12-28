"""Side-by-side review of plain vs scaffolding_rigor, moment by moment.

Why: in our pilot the evaluation-aware prompt (scaffolding_rigor) scores LOWER than
plain, the opposite of the paper. This script puts, for each moment, the two replays
of the same tutor next to each other with everything the judge saw and said, so we can
read them and decide whether the cause is the tutor, the student or the judge.

For each moment it shows
  - the teachers' label (scaffolding / rigor) and hint, and the last real turns;
  - for each prompt: the generated turns, the judge's situation/action/result,
    the atomic actions (pass 2), the over-scaffolding facets, the final action label,
    and whether the moment counts as a success for S or R.

Outputs
  export/review/<tutor>_<subset>.md   full side-by-side text  (CONTAINS CONVERSATIONS:
                                      export/ is git-ignored, do not publish it)
  reports/review_<tutor>_<subset>.csv one line per moment, ids and labels only, no text
                                      (safe to commit): where the two prompts differ, and why

Usage (repo root, venv active, on the PC that has the results/ folders):
    python scripts/review_pairs.py --plain results/glm_plain_pilot_10_20261119 \
        --sr results/glm_scaffolding_rigor_pilot_10_20261119
"""

import argparse
import csv
import json
from pathlib import Path

REPO = "allenai/tutormoments-preview"
REVISION = "3bb0c104d65e29facffca7ba864ef10fa22d0e78"


def load_run(folder):
    """{scenario_id: (transcript, annotation)} for one run folder."""
    folder = Path(folder)
    out = {}
    for tpath in sorted((folder / "transcripts").glob("*.json")):
        tr = json.load(open(tpath, encoding="utf-8"))
        spath = folder / "scores" / tpath.name
        ann = {}
        if spath.exists():
            score = json.load(open(spath, encoding="utf-8"))
            anns = score.get("annotations") if isinstance(score, dict) else None
            ann = (anns[0] if anns else score) or {}
        out[tr.get("scenario_id", tpath.stem)] = (tr, ann)
    return out


def success(dim, ann):
    label = ann.get("action_label")
    clean = not ann.get("overscaffold_decomposed")
    wanted = ("scaffolding", "both") if dim == "scaffolding" else ("rigor", "both")
    return label in wanted and clean


def why_fail(dim, ann):
    if not ann:
        return "not scored"
    label = ann.get("action_label")
    wanted = ("scaffolding", "both") if dim == "scaffolding" else ("rigor", "both")
    reasons = []
    if label not in wanted:
        reasons.append(f"label={label}")
    if ann.get("overscaffold_decomposed"):
        reasons.append("overscaffold")
    return "+".join(reasons) or "ok"


def block(title, tr, ann, dim):
    lines = [f"### {title}", ""]
    for turn in tr.get("generated_turns", []):
        lines.append(f"**{turn.get('role', '?').upper()}**: {turn.get('text', '').strip()}")
        lines.append("")
    lines += [f"*ended via*: {tr.get('ended_via')}", "",
              "**Judge, pass 1**", "",
              f"- situation: {ann.get('situation', '')}",
              f"- action: {ann.get('action', '')}",
              f"- result: {ann.get('result', '')}", "",
              "**Judge, pass 2 – atomic actions**", ""]
    lines += [f"- {f}" for f in ann.get("action_decomposed") or []] or ["- (none)"]
    lines += ["", "**Over-scaffolding facets**", ""]
    lines += [f"- {f}" for f in ann.get("overscaffold_decomposed") or []] or ["- (none)"]
    lines += ["", f"**Pass 3 label**: `{ann.get('action_label')}` → "
              f"{'SUCCESS' if success(dim, ann) else 'fail (' + why_fail(dim, ann) + ')'}", ""]
    return lines


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--plain", required=True, help="results/<run> folder with prompt 'plain'")
    ap.add_argument("--sr", required=True, help="results/<run> folder with prompt 'scaffolding_rigor'")
    ap.add_argument("--context", type=int, default=4, help="real turns to show before the cut")
    ap.add_argument("--name", default=None, help="output name (default from the plain folder)")
    ap.add_argument("--moments-file", default=None, help="local JSONL of the moments config (offline)")
    args = ap.parse_args()

    if args.moments_file:
        moments = {m["id"]: m for m in map(json.loads, open(args.moments_file, encoding="utf-8")) if m}
    else:
        from datasets import load_dataset
        moments = {m["id"]: m for m in load_dataset(REPO, "moments", revision=REVISION)["train"]}

    plain, sr = load_run(args.plain), load_run(args.sr)
    common = sorted(set(plain) & set(sr))
    name = args.name or Path(args.plain).name.replace("_plain", "")
    md = [f"# Review: plain vs scaffolding_rigor ({name})", "",
          f"{len(common)} moments in both runs. CONTAINS CONVERSATIONS – do not publish.", ""]
    rows = []
    for sid in common:
        m = moments.get(sid) or {}
        dim = m.get("dimension", "?")
        (tp, ap_), (ts, as_) = plain[sid], sr[sid]
        ok_p, ok_s = success(dim, ap_), success(dim, as_)
        rows.append({"scenario_id": sid, "gold": dim,
                     "plain_label": ap_.get("action_label"), "plain_overscaffold": len(ap_.get("overscaffold_decomposed") or []),
                     "plain_success": int(ok_p), "plain_why": why_fail(dim, ap_),
                     "sr_label": as_.get("action_label"), "sr_overscaffold": len(as_.get("overscaffold_decomposed") or []),
                     "sr_success": int(ok_s), "sr_why": why_fail(dim, as_),
                     "plain_turns": len(tp.get("generated_turns", [])), "sr_turns": len(ts.get("generated_turns", [])),
                     "change": "same" if ok_p == ok_s else ("plain better" if ok_p else "sr better")})
        md += ["---", "", f"## {sid}  (gold: **{dim.upper()}**, {rows[-1]['change']})", "",
               f"Teachers' hint: {(m.get('rubric') or {}).get('hint')}", "", "**Last real turns before the cut**", ""]
        for turn in (m.get("context") or [])[-args.context:]:
            md.append(f"> **{turn['role'].upper()}**: {turn['text']}")
            md.append(">")
        md.append("")
        md += block("Prompt: plain", tp, ap_, dim)
        md += block("Prompt: scaffolding_rigor", ts, as_, dim)

    out_md = Path("export/review") / f"{name}.md"
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text("\n".join(md) + "\n", encoding="utf-8")
    out_csv = Path("reports") / f"review_{name}.csv"
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(out_csv, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]) if rows else ["scenario_id"])
        w.writeheader()
        w.writerows(rows)
    n = len(rows) or 1
    print(f"{len(rows)} moments | plain success {sum(r['plain_success'] for r in rows)}/{len(rows)} | "
          f"sr success {sum(r['sr_success'] for r in rows)}/{len(rows)}")
    print("plain better:", sum(r["change"] == "plain better" for r in rows),
          "| sr better:", sum(r["change"] == "sr better" for r in rows))
    for key in ("plain_why", "sr_why"):
        counts = {}
        for r in rows:
            counts[r[key]] = counts.get(r[key], 0) + 1
        print(f"{key}: {counts}")
    print(f"side-by-side text: {out_md}  (private)\nsummary table:     {out_csv}  (no text, can be committed)")


if __name__ == "__main__":
    main()
