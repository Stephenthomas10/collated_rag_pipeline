"""
Lightweight query classification — generic/conversational vs document/domain-specific.

Classification strategy
-----------------------
1. Normalise the query (lowercase, strip punctuation, collapse whitespace).
2. Exact-match the normalised text against a set of known generic phrases.
3. If not a match, check whether the word-count is very low (≤ 3) AND every
   token is a greeting word.
4. Everything else defaults to ``"document"`` (safe fallback for RAG).

No model inference is required — this heuristic handles the vast majority of
conversational queries correctly and is instantaneous.
"""

from __future__ import annotations

import re
from enum import Enum

# ---------------------------------------------------------------------------
# Known generic / conversational phrases (matched after normalisation)
# ---------------------------------------------------------------------------

_GENERIC_PHRASES: frozenset[str] = frozenset(
    {
        # Greetings
        "hi",
        "hello",
        "hey",
        "hey there",
        "hi there",
        "howdy",
        "greetings",
        "yo",
        "sup",
        # Status checks
        "how are you",
        "how are you doing",
        "how do you do",
        "hows it going",
        "how is it going",
        "whats up",
        "what is up",
        # Time-of-day
        "good morning",
        "good afternoon",
        "good evening",
        "good night",
        # Thanks
        "thanks",
        "thank you",
        "thank you very much",
        "thanks a lot",
        "many thanks",
        "ty",
        "thx",
        # Identity
        "who are you",
        "what are you",
        "what can you do",
        "tell me about yourself",
        # Farewells
        "bye",
        "goodbye",
        "see you",
        "see ya",
        "later",
        "ciao",
        # Acknowledgements
        "ok",
        "okay",
        "sure",
        "got it",
        "nice",
        "cool",
        "great",
        "awesome",
        "wow",
        "perfect",
        "alright",
        "sounds good",
    }
)

# Greeting words used for the short-query fallback check
_GREETING_WORDS: frozenset[str] = frozenset(
    {
        "hi",
        "hello",
        "hey",
        "howdy",
        "greetings",
        "yo",
        "sup",
        "thanks",
        "ty",
        "thx",
        "bye",
        "goodbye",
        "ok",
        "okay",
    }
)

_PUNCT_RE = re.compile(r"[^\w\s]")


def _normalise(text: str) -> str:
    """Lowercase, strip punctuation, collapse whitespace."""
    text = _PUNCT_RE.sub("", text.lower())
    return " ".join(text.split())


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


class QueryType(str, Enum):
    """Classification labels returned by ``QueryClassifier``."""

    GENERIC = "generic"
    DOCUMENT = "document"


class QueryClassifier:
    """
    Classify a user query as generic (conversational) or document-specific.

    Uses a two-step heuristic:

    1. **Exact phrase match** — checks the normalised query against
       ``_GENERIC_PHRASES``.
    2. **Short-query check** — if the query has ≤ 3 tokens and every token is
       a greeting word, classify as generic.

    Everything else is classified as ``QueryType.DOCUMENT`` so that the RAG
    retrieval path is the safe default.

    Parameters
    ----------
    mode:
        Reserved for future use (e.g. ``"llm"`` for model-based fallback).
        Currently only ``"heuristic"`` is implemented.
    """

    def __init__(self, mode: str = "heuristic") -> None:
        self._mode = mode

    def classify(self, query: str) -> QueryType:
        """
        Return ``QueryType.GENERIC`` or ``QueryType.DOCUMENT``.

        Parameters
        ----------
        query:
            Raw user input string.
        """
        normalised = _normalise(query)

        # ── 1. Exact phrase match ────────────────────────────────────────────
        if normalised in _GENERIC_PHRASES:
            return QueryType.GENERIC

        # ── 2. Short-query greeting fallback ────────────────────────────────
        words = normalised.split()
        if words and len(words) <= 3 and all(w in _GREETING_WORDS for w in words):
            return QueryType.GENERIC

        # ── 3. Default: treat as document/domain query ───────────────────────
        return QueryType.DOCUMENT
