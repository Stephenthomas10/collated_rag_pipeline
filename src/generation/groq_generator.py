"""
Groq API-based answer generator.

Uses the official ``groq`` Python SDK to call Groq's cloud inference
endpoints.  Builds the same grounded RAG prompt used by
``HuggingFaceGenerator`` so grounding behaviour is consistent regardless
of provider.

Configuration
-------------
Set these in ``.env``::

    LLM_PROVIDER=groq
    GROQ_API_KEY=gsk_...
    GROQ_MODEL=llama-3.1-8b-instant

The specified model must be available on your Groq account and support the
chat completions endpoint (all current Groq-hosted models do).

Error handling
--------------
- Missing API key   → ``ValueError`` at construction time (clear message).
- Missing package   → ``RuntimeError`` at construction time.
- API failure       → propagated from ``generate()`` with context; callers
  should catch and fall back to a suitable message.
"""

from __future__ import annotations

import logging
from typing import Any

from src.generation.generator import _build_prompt

logger = logging.getLogger(__name__)

_DEFAULT_MODEL = "llama-3.1-8b-instant"

# Module-level import so the name is patchable in tests.
# Remains None when the package is not installed; the error is raised in __init__.
try:
    from groq import Groq
except ImportError:
    Groq = None  # type: ignore[assignment,misc]


class GroqGenerator:
    """
    Answer generator that calls the Groq chat completions API.

    Implements the same ``generate(query, context_chunks) → str`` interface
    as ``HuggingFaceGenerator`` so the two are interchangeable at call-sites.

    After each successful ``generate()`` call, Groq API token usage is
    available via ``last_usage`` for downstream token accounting.

    Parameters
    ----------
    api_key:
        Groq API key (``gsk_...``).  Never hardcode — always read from
        config or environment variables.
    model:
        Groq model identifier, e.g. ``"llama-3.1-8b-instant"``.
    max_tokens:
        Maximum completion tokens the model may produce.
    timeout:
        HTTP request timeout in seconds.
    """

    def __init__(
        self,
        api_key: str,
        model: str = _DEFAULT_MODEL,
        max_tokens: int = 512,
        timeout: float = 30.0,
    ) -> None:
        if not api_key or not api_key.strip():
            raise ValueError(
                "GROQ_API_KEY is not set. " "Add it to .env: GROQ_API_KEY=gsk_..."
            )
        if Groq is None:
            raise RuntimeError("groq is not installed. Run: uv add groq")
        self._client = Groq(api_key=api_key.strip())
        self._model = model
        self._max_tokens = max_tokens
        self._timeout = timeout
        self.last_usage: dict[str, int] = {}
        logger.info("GroqGenerator ready (model='%s').", self._model)

    # ── Public API ────────────────────────────────────────────────────────────

    def generate(self, query: str, context_chunks: list[dict[str, Any]]) -> str:
        """
        Build a grounded RAG prompt and call the Groq chat completions API.

        Stores Groq's reported token usage in ``self.last_usage`` after each
        successful call so callers can surface exact prompt/completion counts.

        Parameters
        ----------
        query:
            The user's question.
        context_chunks:
            Retrieved / reranked chunks (dicts with ``"text"`` and
            ``"metadata"`` keys).

        Returns
        -------
        str
            The model's answer, stripped of leading/trailing whitespace.

        Raises
        ------
        groq.APIError / groq.APIConnectionError / groq.RateLimitError
            Propagated from the Groq SDK on API failure.
        """
        prompt = _build_prompt(query, context_chunks)
        logger.info(
            "Calling Groq API (model='%s', prompt_chars=%d).",
            self._model,
            len(prompt),
        )

        response = self._client.chat.completions.create(
            model=self._model,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=self._max_tokens,
            timeout=self._timeout,
        )

        # Capture token usage from API response
        usage = getattr(response, "usage", None)
        if usage is not None:
            self.last_usage = {
                "prompt_tokens": getattr(usage, "prompt_tokens", 0),
                "completion_tokens": getattr(usage, "completion_tokens", 0),
                "total_tokens": getattr(usage, "total_tokens", 0),
            }
        else:
            self.last_usage = {}

        answer = response.choices[0].message.content.strip()
        logger.info(
            "Groq answer received (%d chars, usage=%s).",
            len(answer),
            self.last_usage or "unavailable",
        )
        return answer

    # ── Properties ────────────────────────────────────────────────────────────

    @property
    def model_name(self) -> str:
        """The Groq model identifier in use."""
        return self._model

    @property
    def provider(self) -> str:
        """Always ``"groq"`` for this class."""
        return "groq"
