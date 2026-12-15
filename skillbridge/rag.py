"""RAG layer: read files, chunk them, store in Chroma, retrieve by meaning."""
import hashlib
import os
import re
from pathlib import Path

COLLECTION = "skillbridge_notes"
# Default "similar enough" cut-off per backend (see MIN_SIMILARITY in .env to override)
DEFAULT_MIN_SIM = {"hash": 0.12, "minilm": 0.30, "custom": 0.12}


def read_file(path):
    p = Path(path)
    ext = p.suffix.lower()
    if ext in (".txt", ".md", ".markdown"):
        return p.read_text(encoding="utf-8", errors="ignore")
    if ext == ".pdf":
        from pypdf import PdfReader

        reader = PdfReader(str(p))
        return "\n\n".join((page.extract_text() or "") for page in reader.pages)
    raise ValueError(f"Unsupported file type '{ext}'. Use .txt, .md or .pdf")


def _split_long(paragraph, max_chars):
    if len(paragraph) <= max_chars:
        return [paragraph]
    pieces, cur = [], ""
    for sentence in re.split(r"(?<=[.!?])\s+", paragraph):
        while len(sentence) > max_chars:  # no punctuation at all: hard cut
            if cur:
                pieces.append(cur)
                cur = ""
            pieces.append(sentence[:max_chars])
            sentence = sentence[max_chars:]
        if cur and len(cur) + len(sentence) + 1 > max_chars:
            pieces.append(cur)
            cur = sentence
        else:
            cur = f"{cur} {sentence}".strip()
    if cur:
        pieces.append(cur)
    return pieces


def chunk_text(text, max_chars=700):
    """Paragraph-based chunks. A heading always starts a new chunk and stays with its text."""
    paras = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    merged, i = [], 0
    while i < len(paras):
        p = paras[i]
        if p.startswith("#") and "\n" not in p and i + 1 < len(paras):
            merged.append(p + "\n" + paras[i + 1])
            i += 2
        else:
            merged.append(p)
            i += 1
    chunks, cur = [], ""
    for p in merged:
        if p.startswith("#") and cur:
            chunks.append(cur)
            cur = ""
        for piece in _split_long(p, max_chars):
            if cur and len(cur) + len(piece) + 2 > max_chars:
                chunks.append(cur)
                cur = piece
            else:
                cur = f"{cur}\n\n{piece}" if cur else piece
    if cur:
        chunks.append(cur)
    return chunks


class NotesIndex:
    """Local vector store (Chroma).

    EMBEDDINGS=hash   (default) pure-Python embedder, works on locked-down PCs
    EMBEDDINGS=minilm Chroma's MiniLM model: better with synonyms, needs onnxruntime + tokenizers
    """

    def __init__(self, persist_dir=".chroma", embedding_function=None, backend=None):
        import chromadb

        if embedding_function is not None:
            self.backend = "custom"
        else:
            self.backend = (backend or os.getenv("EMBEDDINGS", "hash")).strip().lower()
            if self.backend not in ("hash", "minilm"):
                raise ValueError("EMBEDDINGS must be 'hash' or 'minilm'")
            if self.backend == "hash":
                from embeddings import HashingEmbedding

                embedding_function = HashingEmbedding()
        self._ef = embedding_function  # None = Chroma default (MiniLM)
        self.default_min_sim = DEFAULT_MIN_SIM[self.backend]
        self.client = chromadb.PersistentClient(path=str(persist_dir))
        self._open()

    def _open(self):
        kwargs = {"metadata": {"hnsw:space": "cosine"}}
        if self._ef is not None:
            kwargs["embedding_function"] = self._ef
        # one collection per backend so switching EMBEDDINGS never mixes vector types
        self.col = self.client.get_or_create_collection(f"{COLLECTION}_{self.backend}", **kwargs)

    def reset(self):
        try:
            self.client.delete_collection(f"{COLLECTION}_{self.backend}")
        except Exception:
            pass
        self._open()

    def add_documents(self, docs):
        """docs: {file_name: full_text}. Returns number of chunks stored."""
        ids, texts, metas = [], [], []
        for source, text in docs.items():
            for i, chunk in enumerate(chunk_text(text)):
                ids.append(hashlib.sha1(f"{source}:{i}:{chunk}".encode()).hexdigest()[:20])
                texts.append(chunk)
                metas.append({"source": source, "chunk": i})
        if ids:
            self.col.upsert(ids=ids, documents=texts, metadatas=metas)
        return len(ids)

    def count(self):
        return self.col.count()

    def sources(self):
        got = self.col.get(include=["metadatas"])
        return sorted({m["source"] for m in got["metadatas"]})

    def query(self, text, k=3):
        n = self.count()
        if n == 0 or not text.strip():
            return []
        res = self.col.query(query_texts=[text], n_results=min(k, n))
        return [
            {"text": doc, "source": meta["source"], "sim": round(1 - dist, 3)}
            for doc, meta, dist in zip(
                res["documents"][0], res["metadatas"][0], res["distances"][0]
            )
        ]
