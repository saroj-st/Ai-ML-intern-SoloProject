"""Offline tests for the pure-Python embedder."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from embeddings import HashingEmbedding, embed_text  # noqa: E402
from rag import NotesIndex  # noqa: E402


def cos(a, b):
    return sum(x * y for x, y in zip(a, b))


def test_deterministic_and_normalised():
    v1, v2 = embed_text("I use Django and PostgreSQL"), embed_text("I use Django and PostgreSQL")
    assert v1 == v2
    assert abs(cos(v1, v1) - 1.0) < 1e-9


def test_word_parts_match_but_unrelated_does_not():
    notes = embed_text("I connected Django to PostgreSQL through psycopg2")
    assert cos(embed_text("Postgres"), notes) > 0.1
    assert cos(embed_text("Kubernetes"), notes) < 0.05


def test_empty_text_does_not_crash():
    assert len(embed_text("")) == len(embed_text("the and of"))


def test_default_index_uses_hash_backend_and_ranks_correctly(tmp_path):
    idx = NotesIndex(str(tmp_path / "db"))
    assert idx.backend == "hash"
    idx.add_documents({
        "docker.md": "# Docker\nI tried Docker once and could not understand volumes.",
        "react.md": "# React\nFunction components, props, useState and useEffect.",
    })
    assert idx.query("Docker containers", 1)[0]["source"] == "docker.md"
    assert idx.query("ReactJS React", 1)[0]["source"] == "react.md"
    idx.reset()
    assert idx.count() == 0
