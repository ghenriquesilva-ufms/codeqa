"""Turn source files into retrievable chunks.

Python files are split along the AST (one chunk per function / method, class
headers kept separately) so a retrieved chunk is a meaningful unit with exact
line numbers. Everything else falls back to overlapping line windows.
"""
from __future__ import annotations

import ast
from dataclasses import asdict, dataclass

MAX_LINES = 80
WINDOW = 60
OVERLAP = 10


@dataclass
class Chunk:
    id: int
    path: str
    start: int  # 1-based, inclusive
    end: int  # 1-based, inclusive
    kind: str  # function | class | module | text
    name: str
    text: str

    def to_dict(self) -> dict:
        return asdict(self)

    @property
    def search_text(self) -> str:
        """What gets indexed: the path and symbol name give retrieval useful context."""
        return f"{self.path} {self.name}\n{self.text}"

    @property
    def citation(self) -> str:
        return f"{self.path}:{self.start}-{self.end}"


def _windows(lines: list[str], offset: int, size: int = WINDOW, overlap: int = OVERLAP):
    """Yield (start_line, end_line, text) windows over `lines` (offset = 1-based line of lines[0])."""
    step = max(size - overlap, 1)
    i = 0
    while i < len(lines):
        part = lines[i : i + size]
        if any(ln.strip() for ln in part):
            yield offset + i, offset + i + len(part) - 1, "\n".join(part)
        if i + size >= len(lines):
            break
        i += step


def _emit(out: list, path, start, end, kind, name, lines):
    """Append a chunk for lines[start-1:end], splitting into windows if it is too long."""
    body = lines[start - 1 : end]
    if not any(ln.strip() for ln in body):
        return
    if len(body) <= MAX_LINES:
        out.append((path, start, end, kind, name, "\n".join(body)))
        return
    for n, (s, e, t) in enumerate(_windows(body, start)):
        out.append((path, s, e, kind, f"{name}#{n + 1}", t))


def _last_line(node: ast.stmt) -> int:
    return node.end_lineno or node.lineno  # parsed nodes always have end_lineno; the fallback satisfies typing


def _first_line(node) -> int:
    decos = getattr(node, "decorator_list", [])
    return min([node.lineno] + [d.lineno for d in decos])


def _chunk_python(path: str, source: str) -> list[tuple] | None:
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return None
    lines = source.splitlines()
    out: list[tuple] = []
    covered = [False] * (len(lines) + 2)

    def cover(a, b):
        for n in range(a, b + 1):
            covered[n] = True

    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            s, e = _first_line(node), _last_line(node)
            _emit(out, path, s, e, "function", node.name, lines)
            cover(s, e)
        elif isinstance(node, ast.ClassDef):
            s, e = _first_line(node), _last_line(node)
            methods = [n for n in node.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]
            if e - s + 1 <= MAX_LINES or not methods:
                _emit(out, path, s, e, "class", node.name, lines)
            else:
                header_end = _first_line(methods[0]) - 1
                _emit(out, path, s, header_end, "class", node.name, lines)
                for m in methods:
                    _emit(out, path, _first_line(m), _last_line(m), "function", f"{node.name}.{m.name}", lines)
                # Class-level statements between/after methods (attributes, nested classes).
                prev = header_end
                for m in methods:
                    gap_end = _first_line(m) - 1
                    if gap_end > prev:
                        _emit(out, path, prev + 1, gap_end, "class", node.name, lines)
                    prev = _last_line(m)
                if e > prev:
                    _emit(out, path, prev + 1, e, "class", node.name, lines)
            cover(s, e)

    # Module-level code (imports, constants, docstring) as its own chunks.
    run_start = None
    for n in range(1, len(lines) + 2):
        free = n <= len(lines) and not covered[n]
        if free and run_start is None:
            run_start = n
        elif not free and run_start is not None:
            _emit(out, path, run_start, n - 1, "module", "<module>", lines)
            run_start = None
    return out


def chunk_file(path: str, source: str) -> list[tuple]:
    """Return raw chunk tuples (path, start, end, kind, name, text) for one file."""
    if path.endswith(".py"):
        parsed = _chunk_python(path, source)
        if parsed is not None:
            return parsed
    lines = source.splitlines()
    return [(path, s, e, "text", "", t) for s, e, t in _windows(lines, 1)]


def build_chunks(files: dict[str, str]) -> list[Chunk]:
    chunks: list[Chunk] = []
    for path in sorted(files):
        for p, s, e, kind, name, text in sorted(chunk_file(path, files[path]), key=lambda c: c[1]):
            chunks.append(Chunk(len(chunks), p, s, e, kind, name, text))
    return chunks
