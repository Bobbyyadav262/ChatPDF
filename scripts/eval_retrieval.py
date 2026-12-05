"""Compare retrieval set-ups on an evaluation file.

    python scripts/eval_retrieval.py                       # sample handbook
    python scripts/eval_retrieval.py --pdf my.pdf --cases my_cases.jsonl

The cases file is JSON lines: {"question": ..., "page": 3, "style": "keyword"},
with "page": null for off-topic questions that should return nothing.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from rag import HybridRetriever, chunk_pages, load_pdf  # noqa: E402
from rag.evaluation import evaluate_retrieval, load_cases  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pdf", default=ROOT / "sample_docs" / "brightwave_employee_handbook.pdf")
    parser.add_argument("--cases", default=ROOT / "evals" / "sample_handbook.jsonl")
    parser.add_argument("-k", type=int, default=3)
    args = parser.parse_args()

    chunks = chunk_pages(load_pdf(args.pdf))
    cases = load_cases(args.cases)
    setups: dict[str, dict[str, Any]] = {
        "BM25 only": dict(use_embeddings=False),
        "Hybrid": dict(use_embeddings=True),
        "Hybrid + reranker": dict(use_embeddings=True, reranker="default"),
    }
    print(f"{len(chunks)} chunks, {len(cases)} cases, k={args.k}\n")
    print(f"{'set-up':<20}{'mode':<40}{'hit@1':>7}{'recall@k':>10}{'MRR':>7}{'abstain':>9}")
    for label, kwargs in setups.items():
        retriever = HybridRetriever(chunks, **kwargs)
        r = evaluate_retrieval(retriever, cases, k=args.k)
        print(f"{label:<20}{retriever.mode:<40}{r.hit_at_1:>7.2f}{r.recall_at_k:>10.2f}{r.mrr:>7.2f}"
              f"{r.abstain_rate:>9.2f}")
        for c in r.misses:
            print(f"    miss       p.{c.page} [{c.style}] {c.question}")
        for c in r.false_hits:
            print(f"    false hit  [{c.style}] {c.question}")


if __name__ == "__main__":
    main()
