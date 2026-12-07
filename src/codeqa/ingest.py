"""Collect indexable files from a repository on disk."""
from __future__ import annotations

import os
import subprocess

SKIP_DIRS = {".git", "node_modules", "__pycache__", ".venv", "venv", ".tox", "dist", "build",
             ".mypy_cache", ".pytest_cache", ".idea", ".vscode", "site-packages"}
EXTENSIONS = {".py", ".md", ".rst", ".txt", ".js", ".jsx", ".ts", ".tsx", ".go", ".rs", ".java",
              ".c", ".h", ".cpp", ".toml", ".yaml", ".yml", ".cfg"}
MAX_BYTES = 500_000


def collect_files(root: str) -> dict[str, str]:
    """Map repo-relative posix path -> file text for every indexable file under `root`."""
    root = os.path.abspath(root)
    files: dict[str, str] = {}
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if d not in SKIP_DIRS and not d.endswith(".egg-info"))
        for name in sorted(filenames):
            if os.path.splitext(name)[1].lower() not in EXTENSIONS:
                continue
            full = os.path.join(dirpath, name)
            try:
                if os.path.islink(full) or os.path.getsize(full) > MAX_BYTES:
                    continue
                with open(full, "rb") as fh:
                    raw = fh.read()
            except OSError:
                continue
            if b"\0" in raw:
                continue
            rel = os.path.relpath(full, root).replace(os.sep, "/")
            files[rel] = raw.decode("utf-8", errors="replace")
    return files


def git_commit(root: str) -> str | None:
    try:
        out = subprocess.run(["git", "-C", root, "rev-parse", "HEAD"], capture_output=True, text=True, timeout=10)
        return out.stdout.strip() or None if out.returncode == 0 else None
    except (OSError, subprocess.SubprocessError):
        return None
