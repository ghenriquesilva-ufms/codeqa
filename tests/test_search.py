import numpy as np

from codeqa.bm25 import BM25
from codeqa.embeddings import HashingEmbedder, get_embedder
from codeqa.index import CodeIndex
from codeqa.retrieve import default_mode, path_kind, search


def test_bm25_ranks_matching_doc_first_and_ignores_unknown_terms():
    bm = BM25([["apple", "pie"], ["banana", "split"], ["apple", "apple", "tart"]])
    s = bm.scores(["apple", "zzz"])
    assert s[2] > s[0] > 0 and s[1] == 0


def test_hashing_embedder_is_deterministic_and_normalised():
    e = HashingEmbedder(128)
    a, b = e.embed(["parse command line"]), e.embed(["parse command line"])
    assert np.allclose(a, b) and abs(np.linalg.norm(a[0]) - 1) < 1e-5


def test_get_embedder_rejects_unknown_spec():
    import pytest

    with pytest.raises(ValueError):
        get_embedder("bogus:x")


def test_index_roundtrip(index, tmp_path):
    index.save(str(tmp_path / "idx"))
    loaded = CodeIndex.load(str(tmp_path / "idx"))
    assert [c.to_dict() for c in loaded.chunks] == [c.to_dict() for c in index.chunks]
    assert np.allclose(loaded.vectors, index.vectors)


def test_path_kind():
    assert path_kind("tests/test_x.py") == "test" and path_kind("src/a/test_b.py") == "test"
    assert path_kind("docs/a.md") == "doc" and path_kind("CHANGES.md") == "doc"
    assert path_kind("src/pkg/core.py") == "source"


def test_source_outranks_tests_and_docs_for_same_terms(index):
    hits = search(index, "parse command line arguments", k=4)
    assert hits[0].chunk.path == "pkg/parser.py" and hits[0].chunk.name == "parse_args"


def test_unrelated_query_is_not_confident(index):
    from codeqa.answer import is_confident

    assert search(index, "kubernetes helm chart", k=3) == []  # no lexical overlap -> nothing retrieved
    assert not is_confident([])
    partial = search(index, "database kubernetes helm operator", k=3)  # one real term among unknown ones
    assert partial and not is_confident(partial)


def test_max_per_file_limits_results(index):
    hits = search(index, "parse arguments", k=10, max_per_file=1)
    assert len({h.chunk.path for h in hits}) == len(hits)


def test_default_mode_depends_on_embedder(index):
    assert default_mode(index) == "bm25"
