"""Extract text from a PDF, one entry per page, keeping page numbers."""

from __future__ import annotations

import io
import logging
import re
from pathlib import Path
from typing import BinaryIO

from pypdf import PdfReader
from pypdf.errors import FileNotDecryptedError

from .models import Page

log = logging.getLogger(__name__)

MAX_PAGES = 500  # guards against huge or malicious PDFs tying up a worker


class PdfLoadError(ValueError):
    """A user-facing reason a PDF can't be read."""


def _separate_headings(text: str) -> str:
    """Put a blank line after short heading-like lines so they don't merge into the next sentence."""
    lines = text.split("\n")
    out = []
    for i, line in enumerate(lines):
        stripped = line.strip()
        is_heading = (
            0 < len(stripped) <= 60
            and not stripped.endswith((".", ",", ";", ":", "!", "?", "-"))
            and i + 1 < len(lines)
        )
        out.append(line + ("\n" if is_heading else ""))
    return "\n".join(out)


def _clean(text: str) -> str:
    text = text.replace("­", "")              # soft hyphens
    text = re.sub(r"-\n(\w)", r"\1", text)          # re-join hyphenated line breaks
    text = re.sub(r"[ \t]+", " ", text)
    text = _separate_headings(text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def load_pdf(
    source: str | Path | bytes | BinaryIO,
    doc_name: str | None = None,
    max_pages: int = MAX_PAGES,
) -> list[Page]:
    """Return the non-empty pages of a PDF.

    `source` can be a path, raw bytes or a file-like object (e.g. a Streamlit upload).
    Scanned PDFs without a text layer yield no pages; the UI reports that to the user.
    Raises PdfLoadError for corrupt, password-protected or oversized files.
    """
    if isinstance(source, (str, Path)):
        doc_name = doc_name or Path(source).name
        stream: str | BinaryIO = str(source)
    else:
        stream = io.BytesIO(source if isinstance(source, bytes) else source.read())
    doc_name = doc_name or "document.pdf"

    try:
        reader = PdfReader(stream)
        # Files encrypted with only an owner password open with an empty user password.
        if reader.is_encrypted and not reader.decrypt(""):
            raise FileNotDecryptedError("user password required")
        page_count = len(reader.pages)
    except FileNotDecryptedError as exc:
        raise PdfLoadError("it is password-protected; remove the password and upload it again") from exc
    except Exception as exc:  # pypdf raises many types for malformed files
        log.info("Could not open %s: %s", doc_name, exc)
        raise PdfLoadError("it is not a valid PDF or is damaged") from exc

    if page_count > max_pages:
        raise PdfLoadError(f"it has {page_count} pages, over the {max_pages}-page limit")

    pages: list[Page] = []
    for i, page in enumerate(reader.pages, start=1):
        try:
            raw = page.extract_text() or ""
        except Exception as exc:  # one broken page shouldn't sink the document
            log.warning("Skipping page %d of %s: %s", i, doc_name, exc)
            continue
        text = _clean(raw)
        if text:
            pages.append(Page(doc_name=doc_name, page_number=i, text=text))
    return pages
