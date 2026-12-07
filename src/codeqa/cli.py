"""Command line interface: index, search, ask, eval, serve."""
from __future__ import annotations

import argparse
import json
import os
import sys

DEFAULT_INDEX = os.environ.get("INDEX_DIR", ".codeqa_index")


def _load(args):
    from .index import CodeIndex

    if not os.path.isdir(args.index_dir):
        sys.exit(f"No index at {args.index_dir!r}. Run: codeqa index <repo>")
    return CodeIndex.load(args.index_dir)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="codeqa", description="Ask questions about a codebase.")
    p.add_argument("--index-dir", default=DEFAULT_INDEX)
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("index", help="Index a repository directory")
    s.add_argument("repo")
    s = sub.add_parser("search", help="Show the top retrieved chunks")
    s.add_argument("query")
    s.add_argument("-k", type=int, default=5)
    s.add_argument("--mode", choices=["bm25", "dense", "hybrid"])
    s = sub.add_parser("ask", help="Answer a question (uses an LLM if LLM_MODEL is set)")
    s.add_argument("question")
    s.add_argument("--agent", action="store_true", help="tool-calling agent mode")
    s = sub.add_parser("eval", help="Run the retrieval evaluation")
    s.add_argument("--questions", default="evals/click_questions.jsonl")
    s.add_argument("--json", action="store_true")
    s = sub.add_parser("serve", help="Start the HTTP API and web page")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8000)
    args = p.parse_args(argv)

    if args.cmd == "index":
        from .index import CodeIndex

        idx = CodeIndex.build(args.repo)
        idx.save(args.index_dir)
        print(f"Indexed {len(idx.chunks)} chunks from {len(idx.files)} files "
              f"({idx.embedder.spec}) -> {args.index_dir}")
    elif args.cmd == "search":
        from .retrieve import search

        for h in search(_load(args), args.query, k=args.k, mode=args.mode):
            print(f"{h.chunk.citation:55} {h.chunk.name or h.chunk.kind:30} cov={h.coverage:.2f}")
    elif args.cmd == "ask":
        from .agent import run_agent
        from .answer import ask
        from .llm import llm_from_env

        idx, llm = _load(args), llm_from_env()
        if args.agent:
            if llm is None:
                sys.exit("Agent mode needs an LLM: set LLM_MODEL (see .env.example).")
            ans = run_agent(idx, args.question, llm)
        else:
            ans = ask(idx, args.question, llm)
        print(ans.text)
        for c in ans.citations:
            print(f"  - {c}")
        if ans.steps:
            print("steps:", " -> ".join(ans.steps))
    elif args.cmd == "eval":
        from .eval.run import format_report, load_questions, run_eval

        report = run_eval(_load(args), load_questions(args.questions))
        print(json.dumps(report, indent=2) if args.json else format_report(report))
    elif args.cmd == "serve":
        import uvicorn

        os.environ["INDEX_DIR"] = args.index_dir
        uvicorn.run("codeqa.api:app", host=args.host, port=args.port)


if __name__ == "__main__":
    main()
