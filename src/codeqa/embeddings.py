"""Pluggable embedders.

* ``hashing``  - offline, deterministic feature hashing over code-aware tokens. No downloads, no
  network; behaves like a lexical vector model (no true semantic generalisation).
* ``st:<model>``     - sentence-transformers (``pip install codeqa[st]``), real dense semantics.
* ``openai:<model>`` - any OpenAI-compatible embeddings endpoint (uses the LLM_* env vars).

Every embedder returns L2-normalised float32 rows so dot product == cosine similarity.
"""
from __future__ import annotations

import hashlib
import os
from typing import Protocol

import numpy as np

from .text import tokenize


class Embedder(Protocol):
    spec: str

    def embed(self, texts: list[str]) -> np.ndarray: ...


def _normalise(m: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(m, axis=1, keepdims=True)
    return (m / np.maximum(norms, 1e-12)).astype(np.float32)


class HashingEmbedder:
    def __init__(self, dim: int = 1024):
        self.dim = dim
        self.spec = f"hashing:{dim}"

    def _slot(self, token: str) -> tuple[int, float]:
        h = int.from_bytes(hashlib.blake2b(token.encode(), digest_size=8).digest(), "little")
        return h % self.dim, 1.0 if (h >> 63) & 1 else -1.0

    def embed(self, texts: list[str]) -> np.ndarray:
        m = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row, text in enumerate(texts):
            toks = tokenize(text)
            counts: dict[str, int] = {}
            for t in toks:
                counts[t] = counts.get(t, 0) + 1
            for a, b in zip(toks, toks[1:], strict=False):  # bigrams add a little word-order signal
                counts[f"{a}_{b}"] = counts.get(f"{a}_{b}", 0) + 1
            for tok, c in counts.items():
                idx, sign = self._slot(tok)
                m[row, idx] += sign * (1.0 + np.log(c))
        return _normalise(m)


class SentenceTransformerEmbedder:
    def __init__(self, model: str):
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:  # pragma: no cover
            raise RuntimeError("Install extras: pip install 'codeqa[st]'") from exc
        self.spec = f"st:{model}"
        self._model = SentenceTransformer(model)

    def embed(self, texts: list[str]) -> np.ndarray:  # pragma: no cover - needs model download
        return _normalise(np.asarray(self._model.encode(texts, batch_size=32), dtype=np.float32))


class OpenAIEmbedder:
    def __init__(self, model: str):
        from openai import OpenAI

        self.spec = f"openai:{model}"
        self._model = model
        self._client = OpenAI(base_url=os.environ.get("LLM_BASE_URL") or None,
                              api_key=os.environ.get("LLM_API_KEY") or "none")

    def embed(self, texts: list[str]) -> np.ndarray:  # pragma: no cover - needs network
        rows: list[list[float]] = []
        for i in range(0, len(texts), 64):
            resp = self._client.embeddings.create(model=self._model, input=texts[i : i + 64])
            rows.extend(d.embedding for d in resp.data)
        return _normalise(np.asarray(rows, dtype=np.float32))


def get_embedder(spec: str | None = None) -> Embedder:
    spec = spec or os.environ.get("EMBEDDER") or "hashing"
    kind, _, arg = spec.partition(":")
    if kind == "hashing":
        return HashingEmbedder(int(arg) if arg else 1024)
    if kind == "st" and arg:
        return SentenceTransformerEmbedder(arg)
    if kind == "openai" and arg:
        return OpenAIEmbedder(arg)
    raise ValueError(f"Unknown embedder spec {spec!r} (use hashing | st:<model> | openai:<model>)")
