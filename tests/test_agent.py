import os

from conftest import FakeLLM

from codeqa.agent import RepoTools, run_agent
from codeqa.llm import Reply, ToolCall


def test_agent_uses_tools_then_answers_with_validated_citations(index):
    llm = FakeLLM([
        Reply(None, [ToolCall("c1", "search_code", {"query": "parse args"})]),
        Reply(None, [ToolCall("c2", "read_file", {"path": "pkg/parser.py", "start_line": 5, "end_line": 12})]),
        Reply("parse_args builds a dict (pkg/parser.py:5-12). See also fake/file.py:1-3 and pkg/parser.py:900-999."),
    ])
    ans = run_agent(index, "How are args parsed?", llm)
    assert ans.mode == "agent" and len(ans.steps) == 2
    assert [str(c) for c in ans.citations] == ["pkg/parser.py:5-12"]  # fake file / out-of-range ranges dropped
    tool_msg = [m for m in llm.calls[2] if m["role"] == "tool"][1]
    assert "5:" in tool_msg["content"] or "5: def" in tool_msg["content"]


def test_agent_stops_at_step_limit(index):
    calls = [Reply(None, [ToolCall(f"c{i}", "grep", {"text": "parse"})]) for i in range(3)]
    loop = [*calls, Reply("final pkg/db.py:1-3")]
    ans = run_agent(index, "q", FakeLLM(loop), max_steps=3)
    assert len(ans.steps) == 3 and ans.text.startswith("final")


def test_read_file_blocks_traversal_absolute_paths_and_unindexed_files(index, repo, tmp_path_factory):
    secret = tmp_path_factory.mktemp("outside") / "secret.txt"
    secret.write_text("TOP SECRET")
    tools = RepoTools(index)
    for bad in ("../" + os.path.basename(secret), str(secret), "pkg/../../etc/passwd", "not_indexed.py"):
        assert tools.read_file(path=bad).startswith("Error")


def test_read_file_blocks_symlink_escape(repo, tmp_path_factory):
    from codeqa.embeddings import HashingEmbedder
    from codeqa.index import CodeIndex

    outside = tmp_path_factory.mktemp("outside2") / "secret.py"
    outside.write_text("SECRET = 1\n")
    idx = CodeIndex.build(str(repo), HashingEmbedder(64))
    link = repo / "pkg" / "link.py"
    link.symlink_to(outside)  # created after indexing; also pretend it was indexed
    idx.chunks.append(type(idx.chunks[0])(len(idx.chunks), "pkg/link.py", 1, 1, "text", "", "x"))
    assert RepoTools(idx).read_file(path="pkg/link.py").startswith("Error")


def test_unknown_tool_and_bad_args_are_handled(index):
    tools = RepoTools(index)
    assert tools.call("rm_rf", {}).startswith("Error")
    assert tools.call("grep", {"bogus": 1}) != ""  # extra kwargs are ignored, not a crash
    assert tools.grep("x").startswith("Error")  # too short


def test_grep_is_literal_not_regex(index):
    assert "No matches" in RepoTools(index).grep(".*")
