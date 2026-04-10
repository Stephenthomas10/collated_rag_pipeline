"""
Optional answer validation using a Groq LLM.

The validator takes a draft answer produced by the primary generator and
uses a second LLM call to:

1. Check that the answer is grounded in the provided context chunks.
2. Lightly improve readability if possible.

Design constraints
------------------
- Validation is **off by default** (``ANSWER_VALIDATION_ENABLED=false``).
- It is **safe by construction**: the validation prompt forbids the model
  from introducing facts not present in the retrieved context.
- On any failure (API error, timeout, empty response) the **original answer
  is returned unchanged**.  Validation never silences an answer.
- The validator does not re-call the primary generator; it only polishes
  the draft it receives.

Configuration
-------------
::

    ANSWER_VALIDATION_ENABLED=true
    ANSWER_VALIDATION_PROVIDER=groq
    GROQ_API_KEY=gsk_...
    GROQ_MODEL=llama-3.1-8b-instant
"""

from __future__ import annotations

import logging
from typing import Any

logger = logging.getLogger(__name__)

# Module-level import so the name is patchable in tests.
try:
    from groq import Groq
except ImportError:
    Groq = None  # type: ignore[assignment,misc]

# ---------------------------------------------------------------------------
# Validation prompt
# ---------------------------------------------------------------------------

_VALIDATION_SYSTEM = (
    "You are a quality-checking assistant. "
    "Your only job is to verify and lightly improve a draft answer. "
    "You must NEVER introduce facts not present in the provided context. "
    "Return only the final answer text — no preamble or explanation."
)

_VALIDATION_USER_TEMPLATE = """\
Context chunks:
{context}

Question: {question}

Draft answer: {draft_answer}

Instructions:
- If the draft answer is accurate and grounded in the context, return it \
as-is or with minor readability improvements only.
- If the draft contains unsupported claims, remove them.
- Do not add any information not found in the context chunks.
- Return only the final answer text.

Final answer:"""


def _build_validation_prompt(
    query: str,
    context_chunks: list[dict[str, Any]],
    draft_answer: str,
) -> str:
    context_parts: list[str] = []
    for i, chunk in enumerate(context_chunks, 1):
        source = chunk.get("metadata", {}).get("source_path", "unknown")
        context_parts.append(f"[{i}] (source: {source})\n{chunk['text']}")
    context_str = "\n\n---\n\n".join(context_parts)
    return _VALIDATION_USER_TEMPLATE.format(
        context=context_str,
        question=query,
        draft_answer=draft_answer,
    )


# ---------------------------------------------------------------------------
# Validator class
# ---------------------------------------------------------------------------


class AnswerValidator:
    """
    Validates and optionally polishes a draft answer using the Groq API.

    Parameters
    ----------
    api_key:
        Groq API key.  Raises ``ValueError`` if empty.
    model:
        Groq model to use.  Can be the same model as the primary generator.
    max_tokens:
        Max completion tokens for the validation response.
    timeout:
        HTTP request timeout in seconds.
    """

    def __init__(
        self,
        api_key: str,
        model: str = "llama-3.1-8b-instant",
        max_tokens: int = 512,
        timeout: float = 30.0,
    ) -> None:
        if not api_key or not api_key.strip():
            raise ValueError(
                "GROQ_API_KEY is required for answer validation. "
                "Add it to .env: GROQ_API_KEY=gsk_..."
            )
        if Groq is None:
            raise RuntimeError("groq is not installed. Run: uv add groq")
        self._client = Groq(api_key=api_key.strip())
        self._model = model
        self._max_tokens = max_tokens
        self._timeout = timeout
        logger.info("AnswerValidator ready (model='%s').", self._model)

    def validate(
        self,
        query: str,
        context_chunks: list[dict[str, Any]],
        draft_answer: str,
    ) -> str:
        """
        Validate and optionally improve *draft_answer*.

        Always returns a non-empty string.  Falls back to *draft_answer* on
        any error so callers never receive an empty or ``None`` response.

        Parameters
        ----------
        query:
            Original user question.
        context_chunks:
            The same retrieved / reranked chunks used to generate the draft.
        draft_answer:
            Draft answer to validate.

        Returns
        -------
        str
            Validated (and possibly polished) answer, or *draft_answer* on
            failure.
        """
        if not draft_answer or not draft_answer.strip():
            return draft_answer

        user_prompt = _build_validation_prompt(query, context_chunks, draft_answer)
        logger.info(
            "Validating answer via Groq (model='%s', prompt_chars=%d).",
            self._model,
            len(user_prompt),
        )

        try:
            response = self._client.chat.completions.create(
                model=self._model,
                messages=[
                    {"role": "system", "content": _VALIDATION_SYSTEM},
                    {"role": "user", "content": user_prompt},
                ],
                max_tokens=self._max_tokens,
                timeout=self._timeout,
            )
            validated = response.choices[0].message.content.strip()
            if not validated:
                logger.warning("Validation returned empty response; keeping original.")
                return draft_answer
            logger.info(
                "Validation complete (%d → %d chars).",
                len(draft_answer),
                len(validated),
            )
            return validated
        except Exception as exc:
            logger.warning("Validation failed (%s); returning original answer.", exc)
            return draft_answer

    @property
    def model_name(self) -> str:
        """The Groq model identifier in use."""
        return self._model
