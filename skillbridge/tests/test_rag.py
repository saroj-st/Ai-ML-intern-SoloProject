"""Offline retrieval test using a tiny fake embedder (the real app uses MiniLM)."""
import hashlib
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from chromadb import EmbeddingFunction  # noqa: E402

from rag import NotesIndex  # noqa: E402


class FakeEF(EmbeddingFunction):
    def __init__(self):
        pass

    def __call__(self, input):
        out = []
        for t in input:
            v = [0.0] * 64
            for w in re.findall(r"[a-z]+", t.lower()):
                v[int(hashlib.md5(w.encode()).hexdigest(), 16) % 64] += 1.0
            n = sum(x * x for x in v) ** 0.5 or 1.0
            out.append([x / n for x in v])
        return out

    @staticmethod
    def name():
        return "fake-ef"

    def get_config(self):
        return {}

    @staticmethod
    def build_from_config(config):
        return FakeEF()


def test_index_add_query_reset(tmp_path):
    idx = NotesIndex(str(tmp_path / "db"), embedding_function=FakeEF())
    n = idx.add_documents({
        "docker.md": "# Docker\ncontainers images volumes networking",
        "react.md": "# React\ncomponents props hooks state",
    })
    assert n == 2 and idx.count() == 2
    assert idx.sources() == ["docker.md", "react.md"]
    top = idx.query("docker containers volumes", k=1)[0]
    assert top["source"] == "docker.md" and top["sim"] > 0.3
    idx.reset()
    assert idx.count() == 0 and idx.query("anything") == []
