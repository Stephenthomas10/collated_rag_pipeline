"""
Answer generation supporting both causal LM and seq2seq model architectures.

Architecture detection
----------------------
``_detect_mode`` fetches only the model config (no weights) and checks
``config.is_encoder_decoder``:

- Encoder-decoder (FLAN-T5, T5, BART, mT5, …) → mode ``"seq2seq"``
- Decoder-only / causal LM (GPT-2, Phi, Mistral, LLaMA, …) → mode ``"causal"``

Generation paths
----------------
``"causal"``
    Uses HuggingFace ``pipeline("text-generation", …)``.  The pipeline echoes
    the input prompt in its output, so the prompt prefix is stripped before
    returning.

``"seq2seq"``
    ``text2text-generation`` is no longer a valid pipeline task in current
    Transformers releases, so encoder-decoder models use direct inference:
    ``AutoTokenizer`` + ``AutoModelForSeq2SeqLM`` + ``model.generate()`` +
    ``tokenizer.decode()``.  The decoded output contains the answer only —
    no stripping is required.
"""

import logging
from typing import Any, Protocol, runtime_checkable

logger = logging.getLogger(__name__)


@runtime_checkable
class GeneratorProtocol(Protocol):
    """Interface for answer generators."""

    def generate(self, query: str, context_chunks: list[dict[str, Any]]) -> str:
        """Return a natural-language answer grounded in *context_chunks*."""
        ...


def _detect_mode(model_name: str) -> str:
    """
    Return the generation mode for *model_name*.

    Fetches only the model config JSON — weights are **not** downloaded.

    Returns
    -------
    ``"seq2seq"``
        Encoder-decoder models: T5, FLAN-T5, BART, Pegasus, mT5, …
    ``"causal"``
        Decoder-only models: GPT-2, Phi, Mistral, LLaMA, …
    """
    try:
        from transformers import AutoConfig
    except ImportError as exc:
        raise RuntimeError(
            "transformers is not installed. Run: uv add transformers torch"
        ) from exc

    config = AutoConfig.from_pretrained(model_name, trust_remote_code=True)
    if getattr(config, "is_encoder_decoder", False):
        return "seq2seq"
    return "causal"


def _build_prompt(query: str, context_chunks: list[dict[str, Any]]) -> str:
    """
    Assemble the RAG prompt from a query and retrieved context chunks.

    The same template is used for both generation modes.  For seq2seq models
    the "Answer:" suffix acts as a generation cue; for causal LMs it is the
    continuation point that is later stripped from the output.
    """
    context_parts: list[str] = []
    for i, chunk in enumerate(context_chunks, 1):
        source = chunk.get("metadata", {}).get("source_path", "unknown")
        context_parts.append(f"[{i}] (source: {source})\n{chunk['text']}")

    context_str = "\n\n---\n\n".join(context_parts)

    return (
        "You are a helpful assistant. Answer the question using only the "
        "provided context. If the context does not contain enough information "
        "to answer, state that clearly.\n\n"
        f"Context:\n{context_str}\n\n"
        f"Question: {query}\n\n"
        "Answer:"
    )


class HuggingFaceGenerator:
    """
    Answer generator that auto-selects between two execution paths based on
    the model's architecture:

    - **Causal LM** — ``pipeline("text-generation")``
    - **Seq2seq** — ``AutoTokenizer`` + ``AutoModelForSeq2SeqLM`` + direct
      ``model.generate()`` (avoids the removed ``text2text-generation`` task)

    Large models are downloaded on first use to ``~/.cache/huggingface/``.
    Set ``device=0`` (or higher) to target a specific GPU; ``-1`` means CPU.

    Requires: ``uv add transformers torch``
    """

    def __init__(
        self,
        model_name: str,
        max_new_tokens: int = 256,
        device: int = -1,
    ) -> None:
        logger.info("Loading generation model: '%s'", model_name)
        try:
            from transformers import (
                AutoModelForSeq2SeqLM,
                AutoTokenizer,
                pipeline,
            )
        except ImportError as exc:
            raise RuntimeError(
                "transformers is not installed. Run: uv add transformers torch"
            ) from exc

        mode = _detect_mode(model_name)
        logger.info("Generation mode: '%s' for model '%s'.", mode, model_name)

        self._model_name = model_name
        self._mode = mode
        self._max_new_tokens = max_new_tokens
        # "cpu" when device < 0, otherwise "cuda:<n>"
        self._device_str = "cpu" if device < 0 else f"cuda:{device}"

        if mode == "seq2seq":
            # Direct inference path — text2text-generation pipeline task removed
            # in current Transformers; use tokenizer + model.generate() instead.
            self._tokenizer = AutoTokenizer.from_pretrained(model_name)
            self._model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
            if self._device_str != "cpu":
                self._model = self._model.to(self._device_str)
            self._pipe = None  # unused for seq2seq
        else:
            self._pipe = pipeline(
                "text-generation",
                model=model_name,
                max_new_tokens=max_new_tokens,
                device=device,
                trust_remote_code=True,
            )
            self._tokenizer = None  # unused for causal
            self._model = None

    def generate(self, query: str, context_chunks: list[dict[str, Any]]) -> str:
        """
        Build a RAG prompt and run inference.

        Seq2seq path
            Tokenises the prompt, calls ``model.generate()``, and decodes the
            output tokens.  Returns the answer directly — no prefix to strip.

        Causal path
            Calls the ``text-generation`` pipeline.  Strips the echoed prompt
            prefix from the output so only the newly generated text is returned.
        """
        prompt = _build_prompt(query, context_chunks)
        logger.info(
            "Generating answer with '%s' (mode='%s', prompt_chars=%d).",
            self._model_name,
            self._mode,
            len(prompt),
        )

        if self._mode == "seq2seq":
            return self._generate_seq2seq(prompt)
        return self._generate_causal(prompt)

    def _generate_seq2seq(self, prompt: str) -> str:
        """Encoder-decoder inference via direct model.generate() call."""
        inputs = self._tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=1024,
        )
        if self._device_str != "cpu":
            inputs = {k: v.to(self._device_str) for k, v in inputs.items()}

        output_ids = self._model.generate(
            **inputs,
            max_new_tokens=self._max_new_tokens,
        )
        # output_ids shape: (batch, seq_len) — take first (and only) sequence.
        return self._tokenizer.decode(output_ids[0], skip_special_tokens=True)

    def _generate_causal(self, prompt: str) -> str:
        """Decoder-only inference via the text-generation pipeline."""
        output: list[dict[str, Any]] = self._pipe(prompt)
        generated: str = output[0]["generated_text"]

        # Causal pipelines echo the full input; strip it so only the answer remains.
        if generated.startswith(prompt):
            generated = generated[len(prompt) :].strip()

        return generated
