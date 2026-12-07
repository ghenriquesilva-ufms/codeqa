"""Code-aware tokenization shared by BM25, the hashing embedder and coverage checks."""
from __future__ import annotations

import re

_WORD = re.compile(r"[A-Za-z_][A-Za-z0-9_]*|\d+")
_PART = re.compile(r"[A-Z]+(?=[A-Z][a-z])|[A-Z]?[a-z]+|[A-Z]+|\d+")

# A whitespace-separated string keeps this long word list readable.
STOPWORDS = frozenset(
    """a an the of to in for and or it its this that these those with from by on at as be is are was were
    can could should would do does did how what where which when why who whom i you me my we our your
    use used using uses if then else not no yes into over under about between also any some there
    code file files function method class""".split()  # noqa: SIM905
)


def tokenize(text: str, drop_stop: bool = True) -> list[str]:
    """Split text into lowercase tokens; identifiers are split on snake_case and camelCase.

    A multi-part identifier keeps its joined form too, so `parse_args` yields
    ["parse_args", "parse", "args"] and exact identifier queries still match.
    """
    out: list[str] = []
    for word in _WORD.findall(text):
        low = word.lower().strip("_")
        parts = [p.lower() for p in _PART.findall(word.replace("_", " "))]
        if len(parts) > 1 and low:
            out.append(low)
        out.extend(parts)
    if drop_stop:
        out = [t for t in out if t not in STOPWORDS and len(t) > 1]
    return out
