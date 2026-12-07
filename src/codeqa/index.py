"""Build, save and load the searchable index (JSONL chunks + .npy vectors + metadata)."""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field

import numpy as np

from .bm25 import BM25
from .chunking import Chunk, build_chunks
from .embeddings import Embedder, get_embedder
from .ingest import collect_files, git_commit
from .text import tokenize


@dataclass
class CodeIndex:
    chunks: list[Chunk]
    vectors: np.ndarray
    embedder: Embedder
    repo_root: str | None = None
    commit: str | None = None
    bm25: BM25 = field(init=False)
    chunk_tokens: list[set[str]] = field(init=False)

    def __post_init__(self):
        docs = [tokenize(c.search_text) for c in self.chunks]
        self.bm25 = BM25(docs)
        self.chunk_tokens = [set(d) for d in docs]

    @classmethod
    def build(cls, repo: str, embedder: Embedder | None = None) -> "CodeIndex":
        embedder = embedder or get_embedder()
        files = collect_files(repo)
        chunks = build_chunks(files)
        vectors = embedder.embed([c.search_text for c in chunks]) if chunks else np.zeros((0, 1), np.float32)
        return cls(chunks, vectors, embedder, os.path.abspath(repo), git_commit(repo))

    def save(self, directory: str) -> None:
        os.makedirs(directory, exist_ok=True)
        with open(os.path.join(directory, "chunks.jsonl"), "w", encoding="utf-8") as fh:
            for c in self.chunks:
                fh.write(json.dumps(c.to_dict()) + "\n")
        np.save(os.path.join(directory, "vectors.npy"), self.vectors)
        meta = {"embedder": self.embedder.spec, "repo_root": self.repo_root, "commit": self.commit,
                "num_chunks": len(self.chunks), "num_files": len({c.path for c in self.chunks})}
        with open(os.path.join(directory, "meta.json"), "w") as fh:
            json.dump(meta, fh, indent=2)

    @classmethod
    def load(cls, directory: str) -> "CodeIndex":
        with open(os.path.join(directory, "meta.json")) as fh:
            meta = json.load(fh)
        with open(os.path.join(directory, "chunks.jsonl"), encoding="utf-8") as fh:
            chunks = [Chunk(**json.loads(line)) for line in fh if line.strip()]
        vectors = np.load(os.path.join(directory, "vectors.npy"))
        return cls(chunks, vectors, get_embedder(meta["embedder"]), meta.get("repo_root"), meta.get("commit"))

    @property
    def files(self) -> set[str]:
        return {c.path for c in self.chunks}
