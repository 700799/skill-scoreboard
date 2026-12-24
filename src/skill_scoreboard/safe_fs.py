"""File and text access for content the harness did not write.

A trial workspace, a skill library and a recorded transcript are all produced by
someone else. Opening one of their paths naively can follow a symlink to a host
file, block forever on a FIFO, or raise on bytes that are not UTF-8.
"""

from __future__ import annotations

import os
import stat
import unicodedata
from pathlib import Path
from typing import Any

#: Bidirectional overrides reorder what a terminal or browser shows.
_BIDI = {chr(c) for c in (*range(0x202A, 0x202F), *range(0x2066, 0x206A))}


def is_inside(root: Path, path: Path) -> bool:
    """True when ``path``, with every symlink resolved, is ``root`` or below it."""
    real_root = os.path.realpath(root)
    real = os.path.realpath(path)
    return real == real_root or real.startswith(real_root.rstrip(os.sep) + os.sep)


def read_regular(path: Path, *, limit: int) -> bytes:
    """Up to ``limit`` bytes of a regular file; OSError for anything else.

    Opened non-blocking and checked through the descriptor, so a FIFO cannot
    hang the harness and a device such as ``/dev/zero`` cannot fill memory.
    """
    fd = os.open(path, os.O_RDONLY | getattr(os, "O_NONBLOCK", 0))
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise OSError(f"not a regular file: {path}")
        with os.fdopen(fd, "rb", closefd=False) as fh:
            return fh.read(limit)
    finally:
        os.close(fd)


def write_new(path: Path, text: str) -> None:
    """Write ``text``, replacing a planted symlink instead of writing through it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_symlink():
        path.unlink()
    path.write_text(text, encoding="utf-8", errors="replace")


def printable(text: str) -> str:
    """Drop control characters (terminal escapes) and bidi overrides."""
    return "".join(
        ch
        for ch in text
        if ch in "\n\t" or (unicodedata.category(ch) not in {"Cc", "Cs"} and ch not in _BIDI)
    )


def one_line(text: str, limit: int = 200) -> str:
    return " ".join(printable(text).split())[:limit]


def md_cell(text: object, limit: int = 200) -> str:
    """Text safe inside a Markdown table cell: it cannot end the cell or the row."""
    return one_line(str(text), limit).replace("\\", "\\\\").replace("|", "\\|").replace("`", "'")


def scrub_surrogates(value: Any) -> Any:
    """Replace lone surrogates, which JSON can carry but UTF-8 cannot encode."""
    if isinstance(value, str):
        return value.encode("utf-16", "surrogatepass").decode("utf-16", "replace")
    if isinstance(value, list):
        return [scrub_surrogates(item) for item in value]
    if isinstance(value, dict):
        return {scrub_surrogates(k): scrub_surrogates(v) for k, v in value.items()}
    return value
