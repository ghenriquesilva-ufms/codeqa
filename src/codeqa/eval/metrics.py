"""Retrieval and abstention metrics. Pure functions so they are easy to unit test."""
from __future__ import annotations

import re

from ..chunking import Chunk


def base_name(name: str) -> str:
    return re.sub(r"#\d+$", "", name)  # long symbols are split into name#1, name#2...


def chunk_matches(chunk: Chunk, expected: list[dict]) -> bool:
    """True if the chunk is (or sits inside) one of the expected symbols in the expected file."""
    name = base_name(chunk.name)
    for exp in expected:
        if chunk.path != exp["path"]:
            continue
        sym = exp.get("symbol")
        if not sym or name == sym or name.startswith(sym + "."):
            return True
    return False


def first_relevant_rank(chunks: list[Chunk], expected: list[dict]) -> int | None:
    """1-based rank of the first relevant chunk, or None."""
    for rank, chunk in enumerate(chunks, start=1):
        if chunk_matches(chunk, expected):
            return rank
    return None


def file_hit(chunks: list[Chunk], expected: list[dict]) -> bool:
    files = {e["path"] for e in expected}
    return any(c.path in files for c in chunks)


def summarise(ranks: list[int | None], ks=(1, 3, 5, 10)) -> dict[str, float]:
    """Hit rate @k and mean reciprocal rank from per-question first-relevant ranks."""
    n = len(ranks) or 1
    out = {f"hit@{k}": sum(1 for r in ranks if r is not None and r <= k) / n for k in ks}
    out["mrr"] = sum(1.0 / r for r in ranks if r) / n
    return out


def abstention_scores(confident: list[bool], answerable: list[bool]) -> dict[str, float]:
    """Treat 'abstain' as the positive class for unanswerable questions."""
    tp = sum(1 for c, a in zip(confident, answerable, strict=True) if not c and not a)  # correctly abstained
    fn = sum(1 for c, a in zip(confident, answerable, strict=True) if c and not a)  # answered an unanswerable one
    fp = sum(1 for c, a in zip(confident, answerable, strict=True) if not c and a)  # refused an answerable one
    tn = sum(1 for c, a in zip(confident, answerable, strict=True) if c and a)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"abstain_precision": precision, "abstain_recall": recall, "abstain_f1": f1,
            "answerable_kept": tn / (tn + fp) if tn + fp else 0.0}
