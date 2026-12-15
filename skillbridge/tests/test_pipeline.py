"""Offline end-to-end test of the pipeline with a scripted fake LLM (no network)."""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import pipeline as pl  # noqa: E402
import utils  # noqa: E402
from rag import NotesIndex  # noqa: E402
from test_rag import FakeEF  # noqa: E402


@pytest.fixture
def index(tmp_path):
    idx = NotesIndex(str(tmp_path / "db"), embedding_function=FakeEF())
    idx.add_documents({
        "react_notes.md": "# React\nI built a todo app with useState and useEffect hooks.",
        "docker_attempt.md": "# Docker\nI tried Docker once and could not understand volumes.",
    })
    return idx


def fake_llm(replies):
    queue = list(replies)

    def _call(messages, json_mode=False, temperature=0.2, max_tokens=2500):
        return json.dumps(queue.pop(0))

    return _call


def test_full_pipeline_blocks_hallucinated_evidence(index, monkeypatch):
    monkeypatch.setattr(utils, "call_llm", fake_llm([
        {"role_title": "Dev", "requirements": [
            {"skill": "React", "importance": "must", "context": "ui"},
            {"skill": "Docker", "importance": "nice", "context": "deploy"},
        ]},
        {"results": [
            {"skill": "React", "status": "covered", "evidence_quote": "built a todo app with useState and useEffect hooks",
             "source": "react_notes.md", "confidence": 0.9, "reason": "hands-on"},
            # the model lies: claims Docker is covered with an invented quote
            {"skill": "Docker", "status": "covered", "evidence_quote": "I deployed Docker in production for 3 years",
             "source": "docker_attempt.md", "confidence": 1.0, "reason": "expert"},
        ]},
        {"summary": "Learn Docker.", "steps": [{"days": "1-7", "skill": "Docker", "tasks": ["read docs"], "hours": 10}],
         "mini_project": {"title": "Containerize an app", "description": "d", "skills_practiced": ["Docker"]},
         "pitch_points": ["Built a React todo app"]},
    ]))
    reqs = pl.extract_requirements("Looking for a developer who knows React and Docker well.", "Job post")
    report = pl.analyze_gaps(index, reqs, min_sim=0.05)
    by = {r["skill"]: r for r in report["results"]}
    assert by["React"]["status"] == "covered"
    assert by["Docker"]["status"] == "partial" and "quote_not_verified" in by["Docker"]["flags"]
    assert 0 < report["fit_score"] < 100
    plan = pl.make_plan(report, 14, 2.0)
    assert plan["steps"][0]["skill"] == "Docker" and not plan["warnings"]


def test_short_and_empty_inputs_raise_clear_errors(index):
    with pytest.raises(ValueError):
        pl.extract_requirements("hi")
    empty = NotesIndex.__new__(NotesIndex)
    empty.count = lambda: 0
    with pytest.raises(ValueError):
        pl.analyze_gaps(empty, {"role_title": "x", "requirements": []})


def test_invalid_json_is_retried_then_reported(monkeypatch):
    replies = iter(["not json", "still not json"])
    monkeypatch.setattr(utils, "call_llm", lambda *a, **k: next(replies))
    with pytest.raises(utils.LLMJSONError):
        utils.call_json("s", "u", utils.validate_requirements)
