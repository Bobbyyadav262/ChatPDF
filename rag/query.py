"""Prepare what we search for, and what history we send, in a multi-turn chat."""

from __future__ import annotations

import re

from .retriever import tokenize

_CITATION = re.compile(r"\s*\[S\d+\]")
# Words that only make sense with an earlier question ("can I carry *them* over?").
_REFERRING = frozenset("it its that this they them those these he she his her one ones same".split())
# Openings that signal a follow-up ("and for partners?", "what about part-timers?").
_FOLLOW_UP_START = re.compile(
    r"^\s*(and|but|also|so|or|what about|how about|what if|same for|then)\b", re.IGNORECASE
)
_MAX_FOLLOW_UP_TERMS = 4  # longer questions usually stand on their own


def strip_citation_tags(text: str) -> str:
    """Remove [S#] tags: in history they point at an earlier turn's passages, not the current ones."""
    return _CITATION.sub("", text)


def is_follow_up(question: str) -> bool:
    words = re.findall(r"[a-z']+", question.lower())
    if _FOLLOW_UP_START.match(question):
        return True
    return len(tokenize(question)) <= _MAX_FOLLOW_UP_TERMS and any(w in _REFERRING for w in words)


def contextualize_query(question: str, history: list[dict]) -> str:
    """Free, offline query rewrite: prefix a follow-up with the previous user question.

    Used for search only; the model still sees the question as asked. With an API key,
    `rag.answer.condense_question` gives a better rewrite and this is the fallback.
    """
    previous = next((t["content"] for t in reversed(history) if t["role"] == "user"), None)
    if previous and is_follow_up(question):
        return f"{previous} {question}"
    return question
