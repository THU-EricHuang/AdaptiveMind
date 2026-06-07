"""Embedder with two backends:

1. **APIEmbedder** (default when OPENROUTER_API_KEY is set)
   Calls an OpenAI-compatible /embeddings endpoint (e.g. OpenRouter +
   text-embedding-3-small). Understands semantic similarity — "database" ≈
   "postgresql", "how to deploy" ≈ "deployment steps".

2. **TfidfEmbedder** (automatic fallback when no key is available)
   Pure-numpy keyword matching. Works fully offline and deterministically,
   but has no semantic understanding.

The rest of the codebase uses ``get_embedder()`` and never needs to know which
backend is active.
"""
from __future__ import annotations

import math
import re
from typing import List

import numpy as np

_TOKEN = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> List[str]:
    return _TOKEN.findall(text.lower())


# ── cosine helper (shared by both backends) ──────────────────────────────────

def cosine_topk(query_vec: np.ndarray, matrix: np.ndarray, k: int) -> list[tuple[int, float]]:
    """Return [(row_index, score), ...] top-k by cosine similarity (L2-normalised inputs)."""
    if matrix.shape[0] == 0:
        return []
    sims = matrix @ query_vec
    k = min(k, sims.shape[0])
    idx = np.argpartition(-sims, k - 1)[:k]
    idx = idx[np.argsort(-sims[idx])]
    return [(int(i), float(sims[i])) for i in idx]


def _l2(m: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(m, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return m / norms


# ── Backend 1: API (semantic) ─────────────────────────────────────────────────

class APIEmbedder:
    """Calls OpenAI-compatible /embeddings API. Requires OPENROUTER_API_KEY."""

    @property
    def MODEL(self):
        from . import config
        return config.EMBED_MODEL
    DIM = 1536

    def __init__(self) -> None:
        from . import config
        from openai import OpenAI
        self._client = OpenAI(
            api_key=config.openrouter_key(),
            base_url=config.openrouter_base_url(),
        )
        self._cache: dict[str, np.ndarray] = {}

    def _embed_batch(self, texts: List[str]) -> np.ndarray:
        # deduplicate and use cache
        unique = list(dict.fromkeys(texts))
        missing = [t for t in unique if t not in self._cache]
        if missing:
            resp = self._client.embeddings.create(model=self.MODEL, input=missing)  # type: ignore[arg-type]
            for item in resp.data:
                self._cache[missing[item.index]] = np.array(item.embedding, dtype=np.float64)
        rows = np.stack([self._cache[t] for t in texts])
        return _l2(rows)

    def fit(self, corpus: List[str]) -> "APIEmbedder":
        self._embed_batch(corpus)      # warm cache
        return self

    def transform(self, texts: List[str]) -> np.ndarray:
        return self._embed_batch(texts)

    def fit_transform(self, corpus: List[str]) -> np.ndarray:
        return self.fit(corpus).transform(corpus)


# ── Backend 2: TF-IDF (offline fallback) ─────────────────────────────────────

class TfidfEmbedder:
    def __init__(self) -> None:
        self.vocab: dict[str, int] = {}
        self.idf: np.ndarray | None = None
        self._fitted = False

    def fit(self, corpus: List[str]) -> "TfidfEmbedder":
        doc_freq: dict[str, int] = {}
        tokenized = [tokenize(doc) for doc in corpus]
        for toks in tokenized:
            for w in set(toks):
                doc_freq[w] = doc_freq.get(w, 0) + 1
        self.vocab = {w: i for i, w in enumerate(sorted(doc_freq))}
        n = max(1, len(corpus))
        self.idf = np.ones(len(self.vocab), dtype=np.float64)
        for w, idx in self.vocab.items():
            self.idf[idx] = math.log((1 + n) / (1 + doc_freq[w])) + 1.0
        self._fitted = True
        return self

    def transform(self, texts: List[str]) -> np.ndarray:
        if not self._fitted or self.idf is None:
            raise RuntimeError("TfidfEmbedder must be fit before transform")
        rows = np.zeros((len(texts), len(self.vocab)), dtype=np.float64)
        for r, text in enumerate(texts):
            toks = tokenize(text)
            if not toks:
                continue
            counts: dict[int, int] = {}
            for w in toks:
                idx = self.vocab.get(w)
                if idx is not None:
                    counts[idx] = counts.get(idx, 0) + 1
            inv = 1.0 / len(toks)
            for idx, c in counts.items():
                rows[r, idx] = (c * inv) * self.idf[idx]
        return _l2(rows)

    def fit_transform(self, corpus: List[str]) -> np.ndarray:
        return self.fit(corpus).transform(corpus)


# ── Factory ───────────────────────────────────────────────────────────────────

_embedder_instance = None


def get_embedder():
    """Return a cached embedder: APIEmbedder if key is available, else TfidfEmbedder."""
    global _embedder_instance
    if _embedder_instance is not None:
        return _embedder_instance
    from . import config
    if config.openrouter_key():
        try:
            _embedder_instance = APIEmbedder()
            return _embedder_instance
        except Exception:
            pass
    _embedder_instance = TfidfEmbedder()
    return _embedder_instance
