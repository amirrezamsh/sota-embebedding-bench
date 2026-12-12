"""Bounded text chunking, ported VERBATIM from Knowledge Explorer.

Source: knowledge-explorer/knowledge_explorer/passages.py (``validate_chunking``, ``Passage``,
``chunk_text``). Copied unchanged so that chunk boundaries match KE's candidate unit (PLAN.md 5.1);
only this docstring and the extension helpers at the bottom are new. Pure Python, stdlib only.
Do not "improve" this file: a parity test pins the chunk count of the HDL corpus to KE's.
"""

import hashlib
import re
from bisect import bisect_right
from dataclasses import dataclass

DEFAULT_CHUNK_CHARS = 2000
DEFAULT_OVERLAP_CHARS = 200
MAX_PASSAGE_BYTES = 4000


def validate_chunking(chunk_chars, overlap_chars):
    if type(chunk_chars) is not int or not 256 <= chunk_chars <= MAX_PASSAGE_BYTES:
        raise ValueError("chunk_chars must be an integer between 256 and 4000")
    if type(overlap_chars) is not int or not 0 <= overlap_chars < chunk_chars // 2:
        raise ValueError("overlap_chars must be a nonnegative integer less than half chunk_chars")


@dataclass(frozen=True)
class Passage:
    id: str
    path: str
    start: int
    end: int
    start_line: int | None
    end_line: int | None
    heading: str | None
    text: str
    offset_basis: str = "source_text"
    location: dict | None = None


def chunk_text(
    path: str,
    text: str,
    chunk_chars: int = DEFAULT_CHUNK_CHARS,
    overlap_chars: int = DEFAULT_OVERLAP_CHARS,
) -> list[Passage]:
    validate_chunking(chunk_chars, overlap_chars)
    line_starts = [0] + [m.end() for m in re.finditer("\n", text)]
    boundaries = [m.end() for m in re.finditer(r"\n[ \t]*\r?\n|\n(?=#{1,6} )", text)]
    headings = [
        (m.start(), m.group(1).strip()) for m in re.finditer(r"^#{1,6}[ \t]+(.+)$", text, re.M)
    ]
    heading_offsets = [offset for offset, _ in headings]
    result = []
    start = 0
    while start < len(text):
        end = min(start + chunk_chars, len(text))
        # Bound UTF-8 size as well as characters, including for non-Latin corpora.
        while len(text[start:end].encode("utf-8")) > MAX_PASSAGE_BYTES:
            end = start + max(1, (end - start) * 3 // 4)
        if end < len(text):
            index = bisect_right(boundaries, end) - 1
            if index >= 0 and boundaries[index] >= start + (end - start) // 2:
                end = boundaries[index]
            else:
                newline = text.rfind("\n", start + (end - start) // 2, end)
                if newline != -1:
                    end = newline + 1
        content = text[start:end]
        if content.strip():
            heading_index = bisect_right(heading_offsets, start) - 1
            # A passage that begins with a heading should carry that heading.
            heading = headings[heading_index][1] if heading_index >= 0 else None
            identity = hashlib.sha256(f"{path}\0{start}\0{content}".encode()).hexdigest()[:20]
            result.append(
                Passage(
                    identity,
                    path,
                    start,
                    end,
                    bisect_right(line_starts, start),
                    bisect_right(line_starts, max(start, end - 1)),
                    heading,
                    content,
                    location={
                        "kind": "source_lines",
                        "start_line": bisect_right(line_starts, start),
                        "end_line": bisect_right(line_starts, max(start, end - 1)),
                    },
                )
            )
        if end == len(text):
            break
        start = max(start + 1, end - min(overlap_chars, (end - start) // 3))
    return result


# ---- new in this repo (not from KE) -------------------------------------------------------------
# Extensions KE treats as code (formats.CODE_GRAMMAR_BY_EXTENSION keys); used for the code-vs-doc
# breakdown and for the parity test (KE chunks code with Tree-sitter, everything else with chunk_text).
CODE_EXTENSIONS = frozenset({
    ".v", ".vh", ".sv", ".svh", ".vhd", ".vhdl", ".py", ".js", ".jsx", ".ts", ".tsx", ".go", ".rs",
    ".java", ".kt", ".c", ".h", ".cpp", ".hpp", ".cs", ".rb", ".php", ".swift", ".scala", ".lua",
    ".r", ".sh", ".bash", ".zsh", ".sql", ".ex", ".exs", ".erl", ".hs", ".dart", ".vue", ".svelte",
})


def is_code_docid(docid: str) -> bool:
    dot = docid.rfind(".")
    return dot != -1 and docid[dot:].lower() in CODE_EXTENSIONS
