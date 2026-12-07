"""Hybrid retrieval: BM25 + dense vectors fused with Reciprocal Rank Fusion (RRF)."""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .chunking import Chunk
from .index import CodeIndex
from .text import tokenize

RRF_K = 60
CANDIDATES = 50
DOC_EXT = (".md", ".rst", ".txt")


def path_kind(path: str) -> str:
    """Coarse file category used for the retrieval prior: source | test | doc."""
    low = path.lower()
    parts = low.split("/")
    name = parts[-1]
    in_test_dir = any(p in ("tests", "test", "testing") for p in parts[:-1])
    if in_test_dir or name.startswith("test_") or name.endswith("_test.py"):
        return "test"
    in_doc_dir = any(p in ("docs", "examples") for p in parts[:-1])
    if low.endswith(DOC_EXT) or in_doc_dir or name.startswith(("changes", "changelog", "history")):
        return "doc"
    return "source"


# Multipliers applied after fusion. Questions about "how does X work" are usually answered by source,
# so tests / docs / changelogs are down-weighted rather than excluded. Values were swept on the dev split.
DEFAULT_PRIOR = {"source": 1.0, "test": 0.5, "doc": 0.5}
DEFAULT_NAME_BOOST = 0.0  # swept on dev: no gain over the path prior, so off by default


@dataclass
class Hit:
    chunk: Chunk
    score: float
    coverage: float  # share of query terms present in the chunk (a cheap relevance signal)


def default_mode(index: CodeIndex) -> str:
    """The offline hashing embedder is purely lexical, so fusing it with BM25 only adds noise
    (measured on the dev split). Use hybrid fusion only when a real semantic embedder is configured."""
    return "bm25" if index.embedder.spec.startswith("hashing") else "hybrid"


def _coverage(index: CodeIndex, q_set: set[str], i: int) -> float:
    """IDF-weighted share of query terms present in chunk i.

    Weighting matters: a term that appears everywhere (like the library's own name) says little, while a
    rare query term the chunk lacks (e.g. "postgresql") is strong evidence the question is out of scope.
    Terms absent from the whole corpus get the maximum weight.
    """
    if not q_set:
        return 0.0
    idf = index.bm25.idf
    top = math.log(1 + (index.bm25.n + 0.5) / 0.5)
    total = sum(idf.get(t, top) for t in q_set)
    got = sum(idf.get(t, top) for t in q_set & index.chunk_tokens[i])
    return got / total if total else 0.0


def _ranks(scores: np.ndarray, n: int) -> dict[int, int]:
    order = np.argsort(-scores, kind="stable")[:n]
    return {int(i): r for r, i in enumerate(order) if scores[i] > 0}


def search(index: CodeIndex, query: str, k: int = 8, mode: str | None = None, max_per_file: int = 3,
           prior: dict[str, float] | None = None, name_boost: float | None = None) -> list[Hit]:
    if not index.chunks:
        return []
    mode = mode or default_mode(index)
    q_tokens = tokenize(query)
    fused: dict[int, float] = {}

    if mode in ("bm25", "hybrid"):
        for i, r in _ranks(index.bm25.scores(q_tokens), CANDIDATES).items():
            fused[i] = fused.get(i, 0.0) + 1.0 / (RRF_K + r)
    if mode in ("dense", "hybrid"):
        q_vec = index.embedder.embed([query])[0]
        for i, r in _ranks(index.vectors @ q_vec, CANDIDATES).items():
            fused[i] = fused.get(i, 0.0) + 1.0 / (RRF_K + r)
    if mode not in ("bm25", "dense", "hybrid"):
        raise ValueError(f"unknown mode {mode!r}")

    prior = DEFAULT_PRIOR if prior is None else prior
    name_boost = DEFAULT_NAME_BOOST if name_boost is None else name_boost
    q_set = set(q_tokens)
    for i in list(fused):
        c = index.chunks[i]
        fused[i] *= prior.get(path_kind(c.path), 1.0)
        if name_boost and c.name and q_set:  # reward chunks whose symbol name shares words with the query
            name_toks = set(tokenize(c.name))
            if name_toks:
                fused[i] *= 1.0 + name_boost * len(q_set & name_toks) / len(name_toks)

    hits: list[Hit] = []
    per_file: dict[str, int] = {}
    for i, score in sorted(fused.items(), key=lambda kv: -kv[1]):
        chunk = index.chunks[i]
        if per_file.get(chunk.path, 0) >= max_per_file:  # keep results diverse across files
            continue
        per_file[chunk.path] = per_file.get(chunk.path, 0) + 1
        cov = _coverage(index, q_set, i)
        hits.append(Hit(chunk, score, cov))
        if len(hits) == k:
            break
    return hits
