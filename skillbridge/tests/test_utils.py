"""Offline unit tests (no API key, no network): python -m pytest tests"""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from rag import chunk_text  # noqa: E402
from utils import (  # noqa: E402
    compute_fit_score,
    enforce_grounding,
    parse_json,
    validate_gap_results,
    validate_plan,
    validate_requirements,
    verify_quote,
)

CHUNKS = [{"text": "I built a todo app with useState and useEffect.", "source": "react_notes.md", "sim": 0.6}]


def test_parse_json_plain_fenced_and_wrapped():
    assert parse_json('{"a": 1}') == {"a": 1}
    assert parse_json('```json\n{"a": 1}\n```') == {"a": 1}
    assert parse_json('Sure! Here it is: {"a": 1} Hope that helps') == {"a": 1}


@pytest.mark.parametrize("bad", ["", "no json here", "[1, 2]", '{"a": }'])
def test_parse_json_rejects_bad_input(bad):
    with pytest.raises(ValueError):
        parse_json(bad)


def test_validate_requirements_cleans_and_dedupes():
    out = validate_requirements(
        {"role_title": "Dev", "requirements": [
            {"skill": "React", "importance": "MUST"},
            {"skill": "react"},
            "Git",
            {"skill": "Docker", "importance": "weird"},
            {"skill": ""},
        ]}
    )
    assert [r["skill"] for r in out["requirements"]] == ["React", "Git", "Docker"]
    assert out["requirements"][2]["importance"] == "must"


def test_validate_requirements_keeps_max_three_aliases():
    out = validate_requirements({"requirements": [
        {"skill": "Version control", "aliases": ["Git", "GitHub", "GitLab", "SVN", ""]},
        {"skill": "Docker", "aliases": "not a list"},
    ]})
    assert out["requirements"][0]["aliases"] == ["Git", "GitHub", "GitLab"]
    assert out["requirements"][1]["aliases"] == []


def test_validate_requirements_needs_list():
    with pytest.raises(ValueError):
        validate_requirements({"requirements": "React"})


def test_validate_gap_results_rejects_bad_status():
    with pytest.raises(ValueError):
        validate_gap_results({"results": [{"skill": "X", "status": "great"}]})


def test_verify_quote():
    assert verify_quote("built a todo app with useState", CHUNKS)
    assert verify_quote("Built a TODO app   with useState...", CHUNKS)
    assert not verify_quote("I am a senior React expert", CHUNKS)
    assert not verify_quote("", CHUNKS)


def _item(status, quote):
    return {"skill": "React", "status": status, "evidence_quote": quote,
            "source": "x", "confidence": 0.9, "reason": "r"}


def test_grounding_keeps_verified_covered():
    out = enforce_grounding(_item("covered", "built a todo app with useState"), CHUNKS, 0.3)
    assert out["status"] == "covered" and out["source"] == "react_notes.md" and out["flags"] == []


def test_grounding_downgrades_invented_quote():
    out = enforce_grounding(_item("covered", "I have five years of React experience"), CHUNKS, 0.3)
    assert out["status"] == "partial" and "quote_not_verified" in out["flags"]
    out = enforce_grounding(_item("partial", "something made up here"), CHUNKS, 0.3)
    assert out["status"] == "missing"


def test_grounding_forces_missing_when_notes_unrelated():
    weak = [{"text": "unrelated", "source": "a.md", "sim": 0.1}]
    out = enforce_grounding(_item("covered", "unrelated"), weak, 0.3)
    assert out["status"] == "missing" and "no_relevant_notes" in out["flags"]
    assert enforce_grounding(_item("missing", ""), [], 0.3)["status"] == "missing"


def test_fit_score_weights():
    rs = [{"importance": "must", "status": "covered"},
          {"importance": "must", "status": "missing"},
          {"importance": "nice", "status": "partial"}]
    assert compute_fit_score(rs) == round(100 * (2 + 0 + 0.5) / 5)
    assert compute_fit_score([]) == 0


def test_validate_plan_warns_when_over_budget():
    plan = validate_plan({"steps": [{"days": "1-3", "skill": "Docker", "tasks": ["a"], "hours": 20}]}, 3, 2)
    assert plan["warnings"]
    ok = validate_plan({"steps": [{"days": "1-3", "skill": "Docker", "tasks": ["a"], "hours": 5}]}, 3, 2)
    assert not ok["warnings"]
    with pytest.raises(ValueError):
        validate_plan({"steps": "nope"}, 3, 2)


def test_chunking_keeps_headings_with_text_and_splits_sections():
    text = "# Docker\nI tried it once.\n\n# Git\nbranches and merges.\n\nMore git text."
    chunks = chunk_text(text)
    assert len(chunks) == 2
    assert chunks[0].startswith("# Docker") and "tried it" in chunks[0]
    assert chunks[1].startswith("# Git") and "More git text" in chunks[1]


def test_chunking_splits_long_paragraphs():
    long = ("This is a sentence. " * 200).strip()
    chunks = chunk_text(long, max_chars=300)
    assert len(chunks) > 5 and all(len(c) <= 300 for c in chunks)
