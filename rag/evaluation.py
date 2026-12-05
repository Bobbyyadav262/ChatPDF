"""Retrieval evaluation: does search put the page that holds the answer near the top?

Each case is a question plus the page that answers it, or `page: null` for an
off-topic question that should return nothing. Run `python scripts/eval_retrieval.py`
for a report, and see tests/test_quality.py for the CI quality gates.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

from .models import RetrievedChunk


class Searcher(Protocol):
    def search(self, query: str, k: int = 5) -> list[RetrievedChunk]: ...


@dataclass(frozen=True)
class EvalCase:
    question: str
    page: int | None  # None: off-topic, the retriever should return nothing
    style: str = "keyword"


@dataclass
class EvalReport:
    k: int
    hit_at_1: float  # share of answerable questions whose top result is the right page
    recall_at_k: float  # share with the right page anywhere in the top k
    mrr: float  # mean reciprocal rank of the right page (0 if missing from the top k)
    abstain_rate: float  # share of off-topic questions that returned nothing
    misses: list[EvalCase] = field(default_factory=list)  # answerable, right page not ranked first
    false_hits: list[EvalCase] = field(default_factory=list)  # off-topic but returned results


def load_cases(path: str | Path) -> list[EvalCase]:
    cases = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            cases.append(EvalCase(row["question"], row.get("page"), row.get("style", "keyword")))
    return cases


def evaluate_retrieval(retriever: Searcher, cases: list[EvalCase], k: int = 3) -> EvalReport:
    answerable = [c for c in cases if c.page is not None]
    off_topic = [c for c in cases if c.page is None]
    hits1 = hitsk = 0
    rr_total = 0.0
    misses: list[EvalCase] = []
    false_hits: list[EvalCase] = []

    for case in answerable:
        pages = [r.chunk.page_number for r in retriever.search(case.question, k=k)]
        if case.page in pages:
            rank = pages.index(case.page) + 1
            hitsk += 1
            rr_total += 1.0 / rank
            hits1 += rank == 1
        if not pages or pages[0] != case.page:
            misses.append(case)

    for case in off_topic:
        if retriever.search(case.question, k=k):
            false_hits.append(case)

    n = len(answerable) or 1
    return EvalReport(
        k=k,
        hit_at_1=hits1 / n,
        recall_at_k=hitsk / n,
        mrr=rr_total / n,
        abstain_rate=(len(off_topic) - len(false_hits)) / len(off_topic) if off_topic else 1.0,
        misses=misses,
        false_hits=false_hits,
    )
