"""Regression tests for the judge pass-2 ("decompose") fix in scripts/run_benchmark.py.

With response_format=json_object the judge must answer with a JSON object. GLM sometimes
answered with an object that holds no list, e.g. {"empty": true}. Ai2's _coerce_facets then
turned the keys and values into facets ("empty", "True"), so a tutor with no over-scaffolding
was marked as over-scaffolding. The reply shapes below are the ones found in our pilot review
(reports/review_summary.md). normalize_decompose must return a plain JSON list of real facets.

Run: pytest tests -q
"""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
# the submodule folder ./tutormoments would shadow the installed package: drop the repo root
sys.path[:] = [p for p in sys.path if Path(p or ".").resolve() != ROOT]
sys.path.insert(0, str(ROOT / "scripts"))

from run_benchmark import normalize_decompose  # noqa: E402
from tutormoments.scoring import _coerce_facets  # noqa: E402

# replies seen in the pilot that produced fake facets before the fix
ARTIFACTS = [
    '{"empty": true}',
    '{"empty_array": "[]"}',
    '{"description": null}',
    '{"raw_response": "[]"}',
    '{"text": "None"}',
]


@pytest.mark.parametrize("reply", ARTIFACTS)
def test_ai2_parser_turns_artifacts_into_fake_facets(reply):
    """Documents the bug: Ai2's parser alone returns non-empty facets."""
    assert _coerce_facets(json.loads(reply))


@pytest.mark.parametrize("reply", ARTIFACTS)
def test_fix_returns_no_facets_for_artifacts(reply):
    text, changed = normalize_decompose(reply)
    assert json.loads(text) == []
    assert changed


def test_plain_list_is_unchanged():
    reply = '["The tutor gives away the next step.", "The tutor solves the equation."]'
    text, changed = normalize_decompose(reply)
    assert json.loads(text) == json.loads(reply)
    assert not changed


def test_wrapped_list_is_kept():
    reply = '{"facets": ["The tutor gives away the answer to the student."]}'
    text, _ = normalize_decompose(reply)
    assert json.loads(text) == ["The tutor gives away the answer to the student."]


def test_nested_and_encoded_lists_are_found():
    reply = json.dumps({"result": {"facets": json.dumps(["The tutor explains the whole method."])}})
    text, _ = normalize_decompose(reply)
    assert json.loads(text) == ["The tutor explains the whole method."]


def test_crammed_sentences_are_kept():
    """Ai2's documented 'cram' shape: real sentences spread over keys and values."""
    reply = json.dumps({"The tutor states the answer to the problem.": "The tutor does the computation for the student."})
    text, _ = normalize_decompose(reply)
    assert json.loads(text) == ["The tutor states the answer to the problem.",
                                "The tutor does the computation for the student."]


def test_empty_and_invalid_replies():
    assert json.loads(normalize_decompose("")[0]) == []
    assert json.loads(normalize_decompose("not json at all")[0]) == []
    assert json.loads(normalize_decompose('Here: ["The tutor gives the final answer."]')[0]) == [
        "The tutor gives the final answer."]
