from fastapi.testclient import TestClient

from codeqa.api import create_app
from codeqa.llm import Reply

from conftest import FakeLLM


def test_health_search_and_ask(index):
    c = TestClient(create_app(index))
    assert c.get("/health").json()["indexed_chunks"] == len(index.chunks)
    r = c.get("/search", params={"q": "parse command line arguments"})
    assert r.status_code == 200 and r.json()[0]["citation"].startswith("pkg/parser.py")
    r = c.post("/ask", json={"question": "How are command line arguments parsed?"})
    assert r.status_code == 200 and r.json()["citations"]


def test_ask_validates_input(index):
    c = TestClient(create_app(index))
    assert c.post("/ask", json={"question": "hi"}).status_code == 422
    assert c.post("/ask", json={"question": "x" * 501}).status_code == 422
    assert c.post("/ask", json={"question": "valid question here", "k": 99}).status_code == 422


def test_agent_mode_requires_llm(index):
    c = TestClient(create_app(index))
    assert c.post("/ask", json={"question": "How are args parsed?", "agent": True}).status_code == 400


def test_agent_mode_with_llm(index):
    c = TestClient(create_app(index, FakeLLM([Reply("see pkg/parser.py:5-12")])))
    r = c.post("/ask", json={"question": "How are args parsed?", "agent": True})
    assert r.status_code == 200 and r.json()["citations"] == ["pkg/parser.py:5-12"]


def test_503_without_index(monkeypatch, tmp_path):
    monkeypatch.setenv("INDEX_DIR", str(tmp_path / "missing"))
    monkeypatch.delenv("LLM_MODEL", raising=False)
    with TestClient(create_app()) as c:
        assert c.get("/health").json()["indexed_chunks"] == 0
        assert c.post("/ask", json={"question": "anything at all"}).status_code == 503
        assert c.get("/").status_code == 200  # web page still served
