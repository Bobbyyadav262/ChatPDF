from pathlib import Path

import pytest

from rag import HybridRetriever, chunk_pages, load_pdf
from rag.answer import build_messages, cited_sources, extractive_answer
from rag.models import Page, RetrievedChunk

SAMPLE = Path(__file__).resolve().parent.parent / "sample_docs" / "brightwave_employee_handbook.pdf"


@pytest.fixture(scope="module")
def retriever():
    chunks = chunk_pages(load_pdf(SAMPLE))
    return HybridRetriever(chunks, use_embeddings=False)


def test_load_pdf_keeps_page_numbers():
    pages = load_pdf(SAMPLE)
    assert [p.page_number for p in pages] == [1, 2, 3, 4, 5, 6]
    assert "27 days of paid annual leave" in pages[2].text


def test_chunks_stay_within_one_page_and_overlap():
    text = " ".join(f"Sentence number {i} is here." for i in range(200))
    chunks = chunk_pages([Page("a.pdf", 1, text), Page("a.pdf", 2, "Short page.")], chunk_size=300, overlap=60)
    assert all(len(c.text) <= 300 for c in chunks)
    assert chunks[-1].page_number == 2 and chunks[-1].text == "Short page."
    first, second = chunks[0].text, chunks[1].text
    assert first.split(". ")[-1].rstrip(".") in second  # overlap carried over


@pytest.mark.parametrize("question,page", [
    ("How many days of annual leave do I get?", 3),
    ("Can I work remotely from another country?", 2),
    ("Do AWS certifications count against the learning budget?", 4),
    ("What is the meal allowance when travelling?", 5),
    ("Are AI coding assistants allowed?", 6),
])
def test_retrieval_finds_the_right_page(retriever, question, page):
    top = retriever.search(question, k=3)
    assert top[0].chunk.page_number == page


def test_unrelated_question_returns_nothing(retriever):
    assert retriever.search("zebra quantum volcano", k=3) == []


def test_extractive_answer_cites_sources(retriever):
    results = retriever.search("How many days of annual leave do I get?")
    answer = extractive_answer("How many days of annual leave do I get?", results)
    assert "27 days" in answer
    cites = cited_sources(answer, results)
    assert cites and cites[0].page_number == 3


def test_cited_sources_ignores_unknown_tags(retriever):
    results = [RetrievedChunk(c, 1.0) for c in retriever.chunks[:2]]
    cites = cited_sources("Yes [S2] and [S1][S2] but not [S9].", results)
    assert [c.tag for c in cites] == ["S2", "S1"]


def test_prompt_contains_tagged_sources(retriever):
    results = retriever.search("sick leave", k=2)
    msgs = build_messages("sick leave?", results, history=[{"role": "user", "content": "hi"},
                                                          {"role": "assistant", "content": "hello"}])
    assert msgs[-1]["role"] == "user"
    assert 'tag="S1"' in msgs[-1]["content"] and 'page="3"' in msgs[-1]["content"]
    assert len(msgs) == 3
