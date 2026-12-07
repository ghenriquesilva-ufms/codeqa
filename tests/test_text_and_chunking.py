from codeqa.chunking import MAX_LINES, build_chunks, chunk_file
from codeqa.text import tokenize


def test_tokenize_splits_identifiers_and_keeps_joined_form():
    toks = tokenize("parse_args getHTTPResponse")
    assert {"parse_args", "parse", "args", "gethttpresponse", "http", "response"} <= set(toks)


def test_tokenize_drops_stopwords():
    assert "how" not in tokenize("how does the parser work") and "parser" in tokenize("how does the parser work")


def test_python_is_chunked_by_symbol_with_exact_lines():
    src = "import os\n\n\ndef a():\n    return 1\n\n\n@dec\ndef b():\n    return 2\n"
    chunks = {c[4]: c for c in chunk_file("m.py", src)}
    assert chunks["a"][1:3] == (4, 5)
    assert chunks["b"][1:3] == (8, 10)  # decorator line included
    assert chunks["<module>"][5].startswith("import os")


def test_class_methods_split_only_when_class_is_large():
    small = "class A:\n    def f(self):\n        pass\n"
    assert [c[4] for c in chunk_file("m.py", small)] == ["A"]
    body = "\n".join(f"        x{i} = {i}" for i in range(MAX_LINES))
    big = f"class B:\n    def f(self):\n{body}\n    def g(self):\n        pass\n"
    names = [c[4] for c in chunk_file("m.py", big)]
    assert "B.g" in names and any(n.startswith("B.f") for n in names)


def test_long_function_is_split_into_windows():
    body = "\n".join(f"    x{i} = {i}" for i in range(200))
    names = [c[4] for c in chunk_file("m.py", f"def f():\n{body}\n")]
    assert len(names) > 1 and names[0] == "f#1"


def test_syntax_error_falls_back_to_windows():
    chunks = chunk_file("bad.py", "def (:\n    nope\n")
    assert chunks and chunks[0][3] == "text"


def test_build_chunks_assigns_sequential_ids():
    chunks = build_chunks({"a.py": "def f():\n    pass\n", "b.md": "hello\nworld\n"})
    assert [c.id for c in chunks] == list(range(len(chunks)))
