"""
Local, deterministic text embeddings (feature hashing of word unigrams + bigrams, L2-normalised).
Anthropic has no embeddings endpoint; this keeps retrieval working offline and is swappable for a hosted
embedding model behind the same /v1/embed contract.
"""

import hashlib
import math
import re
import unicodedata

MODEL = "hash-v1"
DIMENSIONS = 384
TOKEN = re.compile(r"[\wঀ-৿]+", re.UNICODE)


def _tokens(text: str) -> list[str]:
    words = TOKEN.findall(unicodedata.normalize("NFC", text).lower())
    return words + [f"{a}_{b}" for a, b in zip(words, words[1:], strict=False)]


def embed(text: str) -> list[float]:
    vec = [0.0] * DIMENSIONS
    for tok in _tokens(text):
        h = int.from_bytes(hashlib.blake2b(tok.encode(), digest_size=8).digest(), "big")
        vec[h % DIMENSIONS] += 1.0 if (h >> 63) & 1 else -1.0
    norm = math.sqrt(sum(v * v for v in vec)) or 1.0
    return [round(v / norm, 6) for v in vec]
