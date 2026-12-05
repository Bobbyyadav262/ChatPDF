"""Hybrid retrieval: BM25 keyword search fused with dense embeddings.

Dense embeddings use fastembed (small ONNX model, CPU only, no API key). If the model
can't be downloaded or loaded, retrieval falls back to BM25 alone, so the app always works.
Results from both rankers are merged with Reciprocal Rank Fusion (RRF).
"""

from __future__ import annotations

import logging
import re
from collections.abc import Iterable
from functools import lru_cache
from typing import Protocol

import numpy as np
from rank_bm25 import BM25Okapi

from .models import Chunk, RetrievedChunk

log = logging.getLogger(__name__)

EMBED_MODEL = "BAAI/bge-small-en-v1.5"
RERANK_MODEL = "Xenova/ms-marco-MiniLM-L-6-v2"  # ~80 MB cross-encoder, CPU only
RERANK_CANDIDATES = 20  # fused results passed to the reranker
_TOKEN = re.compile(r"[a-z0-9]+")
_STOPWORDS = frozenset(
    "a an and are as at be by can do does for from how i if in is it its me my of on or "
    "our so than that the their them there these they this to was we were what when where "
    "which who why will with you your about into".split()
)


def tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN.findall(text.lower()) if t not in _STOPWORDS]


@lru_cache(maxsize=1)
def _load_embedder():
    try:
        from fastembed import TextEmbedding

        return TextEmbedding(EMBED_MODEL)
    except Exception as exc:  # network blocked, model missing, etc.
        log.warning("Dense embeddings unavailable, using BM25 only: %s", exc)
        return None


class Reranker(Protocol):
    def rerank(self, query: str, documents: list[str]) -> Iterable[float]: ...


@lru_cache(maxsize=2)
def _load_reranker(model_name: str) -> Reranker | None:
    try:
        from fastembed.rerank.cross_encoder import TextCrossEncoder

        return TextCrossEncoder(model_name)
    except Exception as exc:
        log.warning("Reranker %s unavailable, using fused ranking: %s", model_name, exc)
        return None


# Cosine-similarity cut-offs for bge-small-en-v1.5, calibrated on the sample handbook:
# on-topic questions scored 0.47-0.82 and off-topic ones 0.39-0.55, so the two ranges overlap.
# A dense-only match (no shared keywords) must clear the higher bar; with keyword hits,
# the lower floor just stops weak dense matches padding the results. Re-check these
# if you change EMBED_MODEL.
MIN_DENSE_SIMILARITY = 0.45
DENSE_ONLY_MIN_SIMILARITY = 0.60


class HybridRetriever:
    def __init__(
        self,
        chunks: list[Chunk],
        use_embeddings: bool = True,
        rrf_k: int = 60,
        min_dense_similarity: float = MIN_DENSE_SIMILARITY,
        dense_only_min_similarity: float = DENSE_ONLY_MIN_SIMILARITY,
        reranker: Reranker | str | None = None,
    ):
        """`reranker`: None for no reranking, "default" for RERANK_MODEL, another
        fastembed cross-encoder name, or any object with a `rerank(query, documents)` method."""
        if not chunks:
            raise ValueError("No text chunks to index")
        self.chunks = chunks
        self.rrf_k = rrf_k
        self.min_dense_similarity = min_dense_similarity
        self.dense_only_min_similarity = dense_only_min_similarity
        if isinstance(reranker, str):
            reranker = _load_reranker(RERANK_MODEL if reranker == "default" else reranker)
        self._reranker: Reranker | None = reranker
        self._bm25 = BM25Okapi([tokenize(c.text) or ["_"] for c in chunks])
        self._embedder = _load_embedder() if use_embeddings else None
        self._vectors: np.ndarray | None = None
        if self._embedder is not None:
            try:
                vecs = np.array(list(self._embedder.embed([c.text for c in chunks])), dtype=np.float32)
                self._vectors = vecs / np.linalg.norm(vecs, axis=1, keepdims=True)
            except Exception as exc:
                log.warning("Embedding failed, using BM25 only: %s", exc)
                self._embedder = None

    @property
    def mode(self) -> str:
        base = "hybrid (BM25 + embeddings)" if self._vectors is not None else "keyword (BM25)"
        return base + (" + reranker" if self._reranker is not None else "")

    def _dense_ranking(self, query: str) -> list[tuple[int, float]]:
        """(chunk index, cosine similarity) for every chunk, best first."""
        assert self._embedder is not None and self._vectors is not None
        q = np.array(list(self._embedder.query_embed(query))[0], dtype=np.float32)
        q /= np.linalg.norm(q)
        sims = self._vectors @ q
        return [(int(i), float(sims[i])) for i in np.argsort(-sims)]

    def search(self, query: str, k: int = 5) -> list[RetrievedChunk]:
        tokens = tokenize(query)
        rankings: list[list[int]] = []
        if tokens:
            bm25 = self._bm25.get_scores(tokens)
            # Only keep chunks that share at least one term with the query.
            keyword = [int(i) for i in np.argsort(-bm25) if bm25[i] > 0]
            if keyword:
                rankings.append(keyword)
        if self._vectors is not None:
            dense = self._dense_ranking(query)
            # Without any keyword hit, only a strong semantic match counts as relevant.
            floor = self.min_dense_similarity if rankings else self.dense_only_min_similarity
            relevant = [i for i, sim in dense if sim >= floor]
            if relevant:
                rankings.append(relevant)

        fused: dict[int, float] = {}
        for ranking in rankings:
            for rank, idx in enumerate(ranking):
                fused[idx] = fused.get(idx, 0.0) + 1.0 / (self.rrf_k + rank + 1)

        ranked = sorted(fused.items(), key=lambda kv: kv[1], reverse=True)
        if self._reranker is not None and len(ranked) > 1:
            ranked = self._rerank(query, ranked[:max(k, RERANK_CANDIDATES)])
        return [RetrievedChunk(self.chunks[i], score) for i, score in ranked[:k]]

    def _rerank(self, query: str, candidates: list[tuple[int, float]]) -> list[tuple[int, float]]:
        """Reorder fused candidates by cross-encoder score. Only reorders: relevance
        filtering already happened, so an off-topic query still returns nothing."""
        assert self._reranker is not None
        try:
            scores = list(self._reranker.rerank(query, [self.chunks[i].text for i, _ in candidates]))
        except Exception as exc:
            log.warning("Reranking failed, using fused ranking: %s", exc)
            return candidates
        order = sorted(range(len(candidates)), key=lambda j: scores[j], reverse=True)
        return [(candidates[j][0], float(scores[j])) for j in order]
