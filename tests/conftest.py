import pytest

from codeqa.embeddings import HashingEmbedder
from codeqa.index import CodeIndex

SAMPLE = {
    "pkg/parser.py": '''"""Argument parsing."""
import re


def parse_args(argv):
    """Parse command line arguments into a dict of options."""
    options = {}
    for arg in argv:
        if arg.startswith("--"):
            options[arg[2:]] = True
    return options


class Tokenizer:
    def split(self, text):
        return text.split()
''',
    "pkg/db.py": '''def connect_database(url):
    """Open a database connection for the given URL."""
    return {"url": url}
''',
    "tests/test_parser.py": '''from pkg.parser import parse_args


def test_parse_args():
    assert parse_args(["--parse", "--args"]) == {"parse": True, "args": True}
''',
    "docs/guide.md": "# Guide\n\nUse parse_args to parse command line arguments. Parsing arguments is easy.\n",
}


@pytest.fixture()
def repo(tmp_path):
    for rel, text in SAMPLE.items():
        path = tmp_path / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    return tmp_path


@pytest.fixture()
def index(repo):
    return CodeIndex.build(str(repo), HashingEmbedder(256))


class FakeLLM:
    """Scripted stand-in for the LLM client: pops one reply per call and records the messages it saw."""

    def __init__(self, replies):
        self.replies, self.calls = list(replies), []

    def chat(self, messages, tools=None, temperature=0.0):
        self.calls.append(messages)
        return self.replies.pop(0)
