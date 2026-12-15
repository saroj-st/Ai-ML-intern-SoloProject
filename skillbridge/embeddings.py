"""Pure-Python embeddings (no onnx, no tokenizers, no torch).

Why: some Windows PCs (college/office Application Control policies) block the compiled files
that MiniLM needs. This embedder only needs the standard library, so it runs everywhere.

How: each text becomes a hashed bag of words plus character 4-grams (so 'Postgres' still
matches 'PostgreSQL' and 'ReactJS' matches 'React'), then is length-normalised so Chroma's
cosine search works. It matches shared words/word parts, not pure synonyms. The pipeline
adds related names (aliases) to each query to make up for that.
"""
import math
import re
import zlib

from chromadb import EmbeddingFunction

DIM = 1024
GRAM = 4
GRAM_WEIGHT = 0.35

STOPWORDS = frozenset(
    """a an and are as at be been but by can could did do does for from had has have how i if in into is it its
    just me my of on once one or our so such than that the their them then there these they this to too up us
    use used using very was we were what when which who why will with would you your also not no yes more most
    some any all each other about over only own same still still than those both via per etc""".split()
)

_WORD = re.compile(r"[a-z0-9][a-z0-9+#]*")


def _slot(feature):
    return zlib.crc32(feature.encode("utf-8")) % DIM


def embed_text(text):
    counts = {}
    for word in _WORD.findall(text.lower()):
        if word in STOPWORDS or len(word) < 2:
            continue
        counts[_slot("w:" + word)] = counts.get(_slot("w:" + word), 0.0) + 1.0
        if len(word) > GRAM:
            for i in range(len(word) - GRAM + 1):
                s = _slot("g:" + word[i : i + GRAM])
                counts[s] = counts.get(s, 0.0) + GRAM_WEIGHT
    vec = [0.0] * DIM
    for slot, c in counts.items():
        vec[slot] = 1.0 + math.log(c) if c >= 1 else c  # sublinear term frequency
    norm = math.sqrt(sum(v * v for v in vec)) or 1.0
    return [v / norm for v in vec]


class HashingEmbedding(EmbeddingFunction):
    def __init__(self):
        pass

    def __call__(self, input):
        return [embed_text(t) for t in input]

    @staticmethod
    def name():
        return "skillbridge-hashing-v1"

    def get_config(self):
        return {}

    @staticmethod
    def build_from_config(config):
        return HashingEmbedding()
