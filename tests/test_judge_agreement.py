"""Tests for the sampling and agreement metrics of scripts/judge_agreement.py (offline)."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:] = [p for p in sys.path if Path(p or ".").resolve() != ROOT]
sys.path.insert(0, str(ROOT / "scripts"))

from judge_agreement import agreement, cohen_kappa, decisions, pick_balanced  # noqa: E402


def test_decisions():
    assert decisions("both", []) == (True, True, False)
    assert decisions("rigor", ["The tutor gives the answer."]) == (False, True, True)
    assert decisions("neither", []) == (False, False, False)


def test_kappa_known_values():
    assert cohen_kappa([1, 1, 0, 0], [1, 1, 0, 0]) == 1.0
    assert cohen_kappa([1, 0, 1, 0], [0, 1, 0, 1]) == -1.0
    # po = 0.8, pe = 0.5 -> kappa 0.6
    a = [1] * 5 + [0] * 5
    b = [1, 1, 1, 1, 0, 0, 0, 0, 1, 0]
    assert abs(cohen_kappa(a, b) - 0.6) < 1e-9


def test_pick_balanced_is_balanced_spread_and_deterministic():
    rows = [{"tutor_model": t, "prompt_mode": p, "scenario_id": f"{t}{p}{i}{d}", "dim": d}
            for t in "ABC" for p in ("plain", "sr") for d in ("scaffolding", "rigor") for i in range(10)]
    pick = pick_balanced(rows, lambda r: r["dim"], 24, seed=1)
    assert len(pick) == 24
    assert sum(r["dim"] == "scaffolding" for r in pick) == 12
    assert len({(r["tutor_model"], r["prompt_mode"]) for r in pick}) == 6
    assert [r["scenario_id"] for r in pick] == [r["scenario_id"] for r in pick_balanced(rows, lambda r: r["dim"], 24, seed=1)]


def test_agreement_counts():
    pairs = [((True, False, False), (True, False, True)), ((False, True, False), (False, True, False))]
    a = agreement(pairs)
    assert a["scaffolds"]["accuracy"] == 1.0
    assert a["overscaffold"]["accuracy"] == 0.5
