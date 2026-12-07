from codeqa.chunking import Chunk
from codeqa.eval.metrics import abstention_scores, chunk_matches, first_relevant_rank, summarise


def chunk(path, name):
    return Chunk(0, path, 1, 2, "function", name, "")


def test_chunk_matches_symbol_prefix_and_window_suffix():
    exp = [{"path": "a.py", "symbol": "Cls.method"}]
    assert chunk_matches(chunk("a.py", "Cls.method"), exp)
    assert chunk_matches(chunk("a.py", "Cls.method#2"), exp)
    assert not chunk_matches(chunk("a.py", "Cls.other"), exp)
    assert not chunk_matches(chunk("b.py", "Cls.method"), exp)
    assert chunk_matches(chunk("a.py", "Cls.method.inner"), exp)


def test_first_relevant_rank_and_summary():
    exp = [{"path": "a.py", "symbol": "f"}]
    assert first_relevant_rank([chunk("x.py", "g"), chunk("a.py", "f")], exp) == 2
    assert first_relevant_rank([chunk("x.py", "g")], exp) is None
    s = summarise([1, 3, None, 11])
    assert s["hit@1"] == 0.25 and s["hit@3"] == 0.5 and s["hit@10"] == 0.5
    assert abs(s["mrr"] - (1 + 1 / 3 + 1 / 11) / 4) < 1e-9


def test_abstention_scores():
    s = abstention_scores(confident=[False, True, False, True], answerable=[False, False, True, True])
    assert s["abstain_precision"] == 0.5 and s["abstain_recall"] == 0.5 and s["answerable_kept"] == 0.5
