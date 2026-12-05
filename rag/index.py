"""Build a search index from uploaded files, reporting any that couldn't be used."""

from __future__ import annotations

import hashlib
from collections.abc import Iterable
from typing import TypedDict

from .chunker import chunk_pages
from .models import Page
from .pdf_loader import PdfLoadError, load_pdf
from .retriever import HybridRetriever


class IndexStats(TypedDict):
    docs: int
    pages: int
    chunks: int
    skipped: list[tuple[str, str]]  # (file name, reason)


def index_key(files: Iterable[tuple[str, bytes]]) -> tuple[tuple[str, str], ...]:
    """A small, stable cache key: each file's name and the SHA-256 of its bytes."""
    return tuple((name, hashlib.sha256(data).hexdigest()) for name, data in files)


def build_index(
    files: list[tuple[str, bytes]], reranker: str | None = "default"
) -> tuple[HybridRetriever | None, IndexStats]:
    """`reranker`: "default", a fastembed cross-encoder name, or None to skip reranking."""
    pages: list[Page] = []
    skipped: list[tuple[str, str]] = []
    for name, data in files:
        try:
            doc_pages = load_pdf(data, doc_name=name)
        except PdfLoadError as exc:
            skipped.append((name, str(exc)))
            continue
        if doc_pages:
            pages.extend(doc_pages)
        else:
            skipped.append((name, "it has no extractable text (it may be a scanned image)"))

    chunks = chunk_pages(pages)
    stats: IndexStats = {
        "docs": len(files) - len(skipped),
        "pages": len(pages),
        "chunks": len(chunks),
        "skipped": skipped,
    }
    if not chunks:
        return None, stats
    return HybridRetriever(chunks, reranker=reranker), stats
