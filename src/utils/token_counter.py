"""
Token counting utility for tracking usage across query, context, and answer.

Tokeniser selection
-------------------
1. ``tiktoken`` (preferred) — fast, no model download, broadly compatible with
   GPT-style tokenisers.  Uses the ``cl100k_base`` encoding (GPT-4 / GPT-3.5).
2. Whitespace fallback — ``len(text.split())``.  Used automatically when
   ``tiktoken`` is not installed; gives a rough but practical estimate.

Usage
-----
::

    counter = TokenCounter()
    usage = counter.count_usage(
        query="What is ACARec?",
        chunks=[{"text": "ACARec is …"}],
        answer="ACARec stands for …",
    )
    print(usage.total_tokens)
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

logger = logging.getLogger(__name__)

_TIKTOKEN_ENCODING = "cl100k_base"  # GPT-4 / GPT-3.5 compatible


@dataclass
class TokenUsage:
    """Structured token usage for one query-answer interaction."""

    query_tokens: int
    chunk_token_counts: list[int] = field(default_factory=list)
    context_tokens: int = 0
    answer_tokens: int = 0
    total_tokens: int = 0


class TokenCounter:
    """
    Count tokens for queries, context chunks, and generated answers.

    Prefers ``tiktoken`` with the ``cl100k_base`` encoding.  Falls back to
    whitespace-split word count when tiktoken is unavailable.
    """

    def __init__(self) -> None:
        self._encoder = None
        try:
            import tiktoken

            self._encoder = tiktoken.get_encoding(_TIKTOKEN_ENCODING)
            logger.debug("TokenCounter: using tiktoken '%s'.", _TIKTOKEN_ENCODING)
        except ImportError:
            logger.debug(
                "TokenCounter: tiktoken not installed; "
                "falling back to whitespace token count."
            )

    def count(self, text: str) -> int:
        """Return the token count for *text*."""
        if not text:
            return 0
        if self._encoder is not None:
            return len(self._encoder.encode(text))
        # Whitespace fallback
        return len(text.split())

    def count_usage(
        self,
        query: str,
        chunks: list[dict],
        answer: str | None = None,
    ) -> TokenUsage:
        """
        Compute a full ``TokenUsage`` for one interaction.

        Parameters
        ----------
        query:
            The user's query string.
        chunks:
            Retrieved / reranked chunks (each a dict with a ``"text"`` key).
        answer:
            The generated answer string, or ``None`` when generation is skipped.

        Returns
        -------
        TokenUsage:
            Structured breakdown of token counts.
        """
        query_tokens = self.count(query)
        chunk_token_counts = [self.count(c.get("text", "")) for c in chunks]
        context_tokens = sum(chunk_token_counts)
        answer_tokens = self.count(answer) if answer else 0
        total_tokens = query_tokens + context_tokens + answer_tokens

        return TokenUsage(
            query_tokens=query_tokens,
            chunk_token_counts=chunk_token_counts,
            context_tokens=context_tokens,
            answer_tokens=answer_tokens,
            total_tokens=total_tokens,
        )
