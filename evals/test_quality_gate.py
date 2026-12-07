"""Regression gate: run in CI after indexing the pinned Click checkout (not part of the default unit tests)."""
import os

import pytest

from codeqa.eval.run import load_questions, run_eval
from codeqa.index import CodeIndex

INDEX_DIR = os.environ.get("INDEX_DIR", ".codeqa_index")
pytestmark = pytest.mark.skipif(not os.path.isdir(INDEX_DIR), reason="no index built")


def test_retrieval_quality_floor():
    questions = os.path.join(os.path.dirname(__file__), "click_questions.jsonl")
    report = run_eval(CodeIndex.load(INDEX_DIR), load_questions(questions))
    test = report["splits"]["test"]
    assert test["retrieval"]["bm25"]["hit@5"] >= 0.60  # measured 0.68 when this gate was set
    assert test["abstention"]["answerable_kept"] >= 0.95
