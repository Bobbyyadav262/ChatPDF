"""Split pages into overlapping, sentence-aligned chunks that never cross a page boundary.

Keeping every chunk inside one page is what lets each answer cite an exact page.
"""

from __future__ import annotations

import re
from collections.abc import Iterable

from .models import Chunk, Page

_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+|\n{2,}")


def _sentences(text: str) -> list[str]:
    # Collapse in-sentence line wraps so chunks read as clean prose.
    return [" ".join(s.split()) for s in _SENTENCE_SPLIT.split(text) if s and s.strip()]


def _join(sentences: list[str]) -> str:
    # Headings (no closing punctuation) end with a newline so they stay separate from the next sentence.
    out = ""
    for s in sentences:
        if out:
            out += "\n" if not out.endswith((".", "!", "?")) else " "
        out += s
    return out


def chunk_pages(pages: Iterable[Page], chunk_size: int = 900, overlap: int = 150) -> list[Chunk]:
    if overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size")

    chunks: list[Chunk] = []
    for page in pages:
        current: list[str] = []
        length = 0
        for sentence in _sentences(page.text):
            # Hard-split very long "sentences" (tables, run-on text).
            pieces = [sentence[i:i + chunk_size] for i in range(0, len(sentence), chunk_size)] or [sentence]
            for piece in pieces:
                if current and length + len(piece) + 1 > chunk_size:
                    chunks.append(Chunk(len(chunks), page.doc_name, page.page_number, _join(current)))
                    # Carry the tail of the previous chunk forward as overlap.
                    tail: list[str] = []
                    tail_len = 0
                    for s in reversed(current):
                        if tail_len + len(s) > overlap:
                            break
                        tail.insert(0, s)
                        tail_len += len(s) + 1
                    current, length = tail, tail_len
                current.append(piece)
                length += len(piece) + 1
        if current:
            chunks.append(Chunk(len(chunks), page.doc_name, page.page_number, _join(current)))
    return chunks
