"""
Generator factory — select and construct the configured LLM generator.

Usage
-----
::

    from src.generation.factory import make_generator
    generator = make_generator(settings)     # respects LLM_PROVIDER in .env

Supported providers
-------------------
``huggingface``
    Local inference via HuggingFace Transformers.  No API key required.
    Downloads model weights on first use to ``~/.cache/huggingface/``.

``groq``
    Cloud inference via the Groq API.  Requires ``GROQ_API_KEY`` in ``.env``.
    Very fast (speculative decoding), no local GPU required.
"""

from __future__ import annotations

import logging
from typing import Any

logger = logging.getLogger(__name__)

_SUPPORTED_PROVIDERS: frozenset[str] = frozenset({"huggingface", "groq"})


def make_generator(settings: Any):
    """
    Return the appropriate generator for the configured ``LLM_PROVIDER``.

    Parameters
    ----------
    settings:
        Application ``Settings`` instance.  Uses:
        - ``settings.llm_provider``
        - ``settings.generation_model`` / ``settings.generation_max_new_tokens``
          (HuggingFace path)
        - ``settings.groq_api_key`` / ``settings.groq_model``
          (Groq path)

    Returns
    -------
    An object implementing ``GeneratorProtocol`` (has a
    ``generate(query, context_chunks) → str`` method).

    Raises
    ------
    ValueError
        Unknown provider name or missing required credentials.
    RuntimeError
        Provider's dependencies are not installed.
    """
    provider = settings.llm_provider.lower()
    logger.info("Initialising generator — provider: '%s'.", provider)

    if provider == "huggingface":
        from src.generation.generator import HuggingFaceGenerator

        return HuggingFaceGenerator(
            settings.generation_model,
            max_new_tokens=settings.generation_max_new_tokens,
        )

    if provider == "groq":
        from src.generation.groq_generator import GroqGenerator

        return GroqGenerator(
            api_key=settings.groq_api_key,
            model=settings.groq_model,
            max_tokens=settings.generation_max_new_tokens,
        )

    raise ValueError(
        f"Unknown LLM provider: '{provider}'. "
        f"Supported providers: {sorted(_SUPPORTED_PROVIDERS)}."
    )


def make_validator(settings: Any):
    """
    Return an ``AnswerValidator`` if validation is enabled, else ``None``.

    Parameters
    ----------
    settings:
        Application ``Settings`` instance.

    Returns
    -------
    ``AnswerValidator`` or ``None``
    """
    if not settings.answer_validation_enabled:
        return None

    provider = settings.answer_validation_provider.lower()
    if provider == "groq":
        from src.generation.validator import AnswerValidator

        return AnswerValidator(
            api_key=settings.groq_api_key,
            model=settings.groq_model,
        )

    raise ValueError(
        f"Unknown validation provider: '{provider}'. "
        "Currently only 'groq' is supported."
    )
