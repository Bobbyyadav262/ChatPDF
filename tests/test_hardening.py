"""Tests for production hardening: bad PDFs, relevance cut-off, index cache keys, rate limits."""

import hashlib
import io
from pathlib import Path

import pytest
from pypdf import PageObject, PdfWriter

from rag import HybridRetriever, chunk_pages, load_pdf
from rag.index import build_index, index_key
from rag.pdf_loader import PdfLoadError
from rag.rate_limit import SlidingWindowLimiter

SAMPLE = Path(__file__).resolve().parent.parent / "sample_docs" / "brightwave_employee_handbook.pdf"


def _blank_pdf(pages: int, password: str | None = None, user_password: str = "") -> bytes:
    writer = PdfWriter()
    for _ in range(pages):
        writer.add_blank_page(width=200, height=200)
    if password is not None:
        writer.encrypt(user_password=user_password, owner_password=password)
    buf = io.BytesIO()
    writer.write(buf)
    return buf.getvalue()


def _encrypted_sample(user_password: str) -> bytes:
    writer = PdfWriter(clone_from=str(SAMPLE))
    writer.encrypt(user_password=user_password, owner_password="owner-secret")
    buf = io.BytesIO()
    writer.write(buf)
    return buf.getvalue()


# ---------- 1. corrupt / encrypted / oversized PDFs ----------

def test_corrupt_pdf_raises_friendly_error():
    with pytest.raises(PdfLoadError, match="not a valid PDF"):
        load_pdf(b"this is definitely not a pdf", doc_name="junk.pdf")


def test_password_protected_pdf_raises_friendly_error():
    with pytest.raises(PdfLoadError, match="password"):
        load_pdf(_encrypted_sample(user_password="hunter2"), doc_name="locked.pdf")


def test_encrypted_pdf_without_user_password_still_loads():
    pages = load_pdf(_encrypted_sample(user_password=""), doc_name="owner-only.pdf")
    assert len(pages) == 6


def test_pdf_over_page_limit_is_rejected():
    with pytest.raises(PdfLoadError, match="page limit"):
        load_pdf(_blank_pdf(7), doc_name="big.pdf", max_pages=5)


def test_page_that_fails_extraction_is_skipped(monkeypatch):
    original = PageObject.extract_text
    calls = {"n": 0}

    def flaky(self, *args, **kwargs):
        calls["n"] += 1
        if calls["n"] == 2:
            raise ValueError("broken content stream")
        return original(self, *args, **kwargs)

    monkeypatch.setattr(PageObject, "extract_text", flaky)
    pages = load_pdf(SAMPLE)
    assert [p.page_number for p in pages] == [1, 3, 4, 5, 6]


def test_build_index_skips_bad_files_with_reason_and_keeps_good_ones():
    retriever, stats = build_index([("junk.pdf", b"garbage"), (SAMPLE.name, SAMPLE.read_bytes())])
    assert retriever is not None
    assert stats["docs"] == 1 and stats["pages"] == 6
    [(name, reason)] = stats["skipped"]
    assert name == "junk.pdf" and "not a valid PDF" in reason


def test_build_index_reports_scanned_pdf_as_skipped():
    retriever, stats = build_index([("scan.pdf", _blank_pdf(2))])
    assert retriever is None
    [(name, reason)] = stats["skipped"]
    assert name == "scan.pdf" and "no extractable text" in reason


# ---------- 2. relevance cut-off with embeddings on ----------

@pytest.fixture(scope="module")
def hybrid():
    r = HybridRetriever(chunk_pages(load_pdf(SAMPLE)), use_embeddings=True)
    if r.mode.startswith("keyword"):
        pytest.skip("embedding model unavailable")
    return r


@pytest.mark.parametrize("question", [
    "zebra quantum volcano",
    "explain photosynthesis",
    "asdkjh qwe zxc",
])
def test_hybrid_returns_nothing_for_unrelated_questions(hybrid, question):
    assert hybrid.search(question, k=5) == []


@pytest.mark.parametrize("question,page", [
    ("How many days of annual leave do I get?", 3),
    ("Are AI coding assistants allowed?", 6),  # lowest embedding similarity of the sample set
    ("can I expense dinner on a trip", 5),
])
def test_hybrid_still_finds_relevant_pages(hybrid, question, page):
    top = hybrid.search(question, k=5)
    assert top and top[0].chunk.page_number == page


# ---------- 4. cache key is a content hash, not the raw bytes ----------

def test_index_key_uses_sha256_of_content():
    data = b"%PDF-fake"
    assert index_key([("a.pdf", data)]) == (("a.pdf", hashlib.sha256(data).hexdigest()),)


def test_index_key_changes_when_content_changes():
    assert index_key([("a.pdf", b"one")]) != index_key([("a.pdf", b"two")])


# ---------- 5. rate limiter for the owner's API key ----------

class FakeClock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now


def test_limiter_blocks_after_max_events_in_window():
    limiter = SlidingWindowLimiter(max_events=2, window_seconds=60, clock=FakeClock())
    assert limiter.try_acquire("s1") and limiter.try_acquire("s1")
    assert not limiter.try_acquire("s1")


def test_limiter_keys_are_independent():
    limiter = SlidingWindowLimiter(max_events=1, window_seconds=60, clock=FakeClock())
    assert limiter.try_acquire("s1")
    assert limiter.try_acquire("s2")
    assert not limiter.try_acquire("s1")


def test_limiter_allows_again_after_window_passes():
    clock = FakeClock()
    limiter = SlidingWindowLimiter(max_events=1, window_seconds=60, clock=clock)
    assert limiter.try_acquire("s1")
    clock.now = 61
    assert limiter.try_acquire("s1")


def test_limiter_forgets_expired_keys():
    clock = FakeClock()
    limiter = SlidingWindowLimiter(max_events=1, window_seconds=60, clock=clock)
    limiter._SWEEP_AT = 2
    for key in ("a", "b", "c"):
        limiter.try_acquire(key)
    clock.now = 61
    limiter.try_acquire("d")
    assert set(limiter._events) == {"d"}


def test_limiter_with_zero_limit_blocks_everything():
    limiter = SlidingWindowLimiter(max_events=0, window_seconds=60, clock=FakeClock())
    assert not limiter.try_acquire("s1")
