"""FastAPI service: /ask, /search, /health and a minimal web page."""
from __future__ import annotations

import os
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from .agent import run_agent
from .answer import ask
from .index import CodeIndex
from .llm import LLM, llm_from_env
from .retrieve import search

STATIC = Path(__file__).parent / "static"


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=500)
    k: int = Field(6, ge=1, le=20)
    agent: bool = False


def create_app(index: CodeIndex | None = None, llm: LLM | None = None) -> FastAPI:
    state: dict = {"index": index, "llm": llm}

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if state["index"] is None:
            directory = os.environ.get("INDEX_DIR", ".codeqa_index")
            if os.path.isdir(directory):
                state["index"] = CodeIndex.load(directory)
        if state["llm"] is None:
            state["llm"] = llm_from_env()
        yield

    app = FastAPI(title="codeqa", version="0.1.0", lifespan=lifespan)

    def need_index() -> CodeIndex:
        if state["index"] is None:
            raise HTTPException(503, "No index loaded. Run `codeqa index <repo>` and set INDEX_DIR.")
        return state["index"]

    @app.get("/health")
    def health():
        idx = state["index"]
        return {"status": "ok", "indexed_chunks": len(idx.chunks) if idx else 0,
                "llm": bool(state["llm"]), "repo_commit": idx.commit if idx else None}

    @app.get("/search")
    def search_endpoint(q: str = Query(min_length=2, max_length=300), k: int = Query(8, ge=1, le=30)):
        hits = search(need_index(), q, k=k)
        return [{"citation": h.chunk.citation, "name": h.chunk.name, "kind": h.chunk.kind,
                 "score": round(h.score, 5), "coverage": round(h.coverage, 2), "text": h.chunk.text} for h in hits]

    @app.post("/ask")
    def ask_endpoint(req: AskRequest):
        idx = need_index()
        if req.agent:
            if state["llm"] is None:
                raise HTTPException(400, "Agent mode needs an LLM: set LLM_MODEL (see .env.example).")
            return run_agent(idx, req.question, state["llm"]).to_dict()
        return ask(idx, req.question, state["llm"], k=req.k).to_dict()

    @app.get("/", include_in_schema=False)
    def home():
        return FileResponse(STATIC / "index.html")

    return app


app = create_app()
