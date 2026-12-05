"""Reads the engine's C++ sources for the architecture tests that look for calls in them."""
from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CPP_SUFFIXES = {".cpp", ".cc", ".c", ".hpp", ".h", ".inc", ".inl", ".cu", ".cuh"}
COMMENT_OR_STRING = re.compile(
    r'R"(?P<delimiter>[^\s()\\]{0,16})\(.*?\)(?P=delimiter)"|'
    r'//[^\n]*|/\*.*?\*/|"(?:\\.|[^"\\\n])*"|(?<!\w)(?:u8|[uUL])?\'(?:\\.|[^\'\\\n])*\'', re.DOTALL)


def strip_comments_and_strings(text: str) -> str:
    """Gets C++ text with each comment and literal replaced by a space, so that a search finds only code."""
    return COMMENT_OR_STRING.sub(" ", text)


def iter_cpp_code(*tops: str):
    """Yields (path relative to the repository, code without comments and literals) for each C++ file under `tops`."""
    for top in tops:
        for path in sorted((ROOT / top).rglob("*")):
            if path.suffix in CPP_SUFFIXES:
                text = path.read_text(encoding="utf-8", errors="replace")
                yield path.relative_to(ROOT).as_posix(), strip_comments_and_strings(text)
