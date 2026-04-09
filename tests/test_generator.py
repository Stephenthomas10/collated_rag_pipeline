"""
Tests for the generation module.

All tests are fully offline — no HuggingFace model weights are downloaded.

Strategy
--------
- ``_detect_mode`` is tested by mocking ``transformers.AutoConfig``.
- ``_build_prompt`` is a pure function; tested directly.
- ``HuggingFaceGenerator`` is tested by constructing instances via
  ``object.__new__`` and injecting mocks, bypassing ``__init__`` entirely:

  * ``_make_causal_generator`` — injects a mock ``_pipe`` (text-generation path).
  * ``_make_seq2seq_generator`` — injects a mock ``_tokenizer`` + ``_model``
    (direct model.generate() path).
"""

from typing import Any
from unittest.mock import MagicMock, patch

from src.generation.generator import (
    HuggingFaceGenerator,
    _build_prompt,
    _detect_mode,
)

# ── _detect_mode ──────────────────────────────────────────────────────────────


def _make_config(is_encoder_decoder: bool) -> MagicMock:
    cfg = MagicMock()
    cfg.is_encoder_decoder = is_encoder_decoder
    return cfg


def test_detect_seq2seq_model():
    """is_encoder_decoder=True → 'seq2seq'."""
    with patch(
        "transformers.AutoConfig.from_pretrained", return_value=_make_config(True)
    ):
        result = _detect_mode("google/flan-t5-small")
    assert result == "seq2seq"


def test_detect_causal_lm():
    """is_encoder_decoder=False → 'causal'."""
    with patch(
        "transformers.AutoConfig.from_pretrained", return_value=_make_config(False)
    ):
        result = _detect_mode("microsoft/phi-2")
    assert result == "causal"


def test_detect_missing_attribute_defaults_to_causal():
    """Models whose config lacks is_encoder_decoder are treated as causal LMs."""
    cfg = MagicMock(spec=[])  # no attributes → getattr falls back to False
    with patch("transformers.AutoConfig.from_pretrained", return_value=cfg):
        result = _detect_mode("some/obscure-model")
    assert result == "causal"


# ── _build_prompt ─────────────────────────────────────────────────────────────


def _chunk(text: str, source: str = "doc.txt") -> dict[str, Any]:
    return {"text": text, "metadata": {"source_path": source}, "score": 0.9}


def test_build_prompt_contains_query():
    prompt = _build_prompt("What is RAG?", [_chunk("RAG stands for retrieval.")])
    assert "What is RAG?" in prompt


def test_build_prompt_contains_context_text():
    prompt = _build_prompt("Q?", [_chunk("Some context here.")])
    assert "Some context here." in prompt


def test_build_prompt_contains_source():
    prompt = _build_prompt("Q?", [_chunk("text", source="report.pdf")])
    assert "report.pdf" in prompt


def test_build_prompt_numbers_chunks():
    chunks = [_chunk("first"), _chunk("second")]
    prompt = _build_prompt("Q?", chunks)
    assert "[1]" in prompt
    assert "[2]" in prompt


def test_build_prompt_ends_with_answer_marker():
    prompt = _build_prompt("Q?", [_chunk("ctx")])
    assert prompt.rstrip().endswith("Answer:")


def test_build_prompt_empty_chunks():
    prompt = _build_prompt("Q?", [])
    assert "Q?" in prompt
    assert "Answer:" in prompt


# ── Test helpers ──────────────────────────────────────────────────────────────


def _make_causal_generator(raw_output: str) -> HuggingFaceGenerator:
    """
    Causal LM generator that uses a mock pipeline.

    ``_pipe(prompt)`` returns ``[{"generated_text": raw_output}]``.
    """
    gen = object.__new__(HuggingFaceGenerator)
    gen._model_name = "mock-causal"
    gen._mode = "causal"
    gen._max_new_tokens = 256
    gen._device_str = "cpu"
    gen._pipe = MagicMock(return_value=[{"generated_text": raw_output}])
    gen._tokenizer = None
    gen._model = None
    return gen


def _make_seq2seq_generator(decoded_answer: str) -> HuggingFaceGenerator:
    """
    Seq2seq generator that uses mock tokenizer + model.

    ``tokenizer(prompt, ...)`` returns mock inputs.
    ``model.generate(**inputs, ...)`` returns ``[mock_ids]``.
    ``tokenizer.decode(mock_ids, ...)`` returns *decoded_answer*.
    """
    gen = object.__new__(HuggingFaceGenerator)
    gen._model_name = "mock-seq2seq"
    gen._mode = "seq2seq"
    gen._max_new_tokens = 256
    gen._device_str = "cpu"
    gen._pipe = None

    mock_ids = MagicMock(name="output_ids")
    mock_inputs = {"input_ids": MagicMock(name="input_ids")}

    mock_tokenizer = MagicMock(name="tokenizer")
    mock_tokenizer.return_value = mock_inputs  # tokenizer(prompt, ...) → inputs
    mock_tokenizer.decode.return_value = decoded_answer

    mock_model = MagicMock(name="model")
    mock_model.generate.return_value = [mock_ids]  # [output_ids_sequence]

    gen._tokenizer = mock_tokenizer
    gen._model = mock_model
    return gen


# ── Causal LM path ────────────────────────────────────────────────────────────


def test_causal_strips_prompt_prefix():
    """text-generation output that echoes the prompt has the prompt removed."""
    query = "What is RAG?"
    chunks = [_chunk("RAG is a retrieval technique.")]
    prompt = _build_prompt(query, chunks)
    full_output = prompt + " It combines retrieval with generation."

    gen = _make_causal_generator(full_output)
    result = gen.generate(query, chunks)

    assert result == "It combines retrieval with generation."
    assert not result.startswith("You are a helpful")


def test_causal_no_echo_returned_as_is():
    """If the causal output does not start with the prompt, return it unchanged."""
    gen = _make_causal_generator("Direct answer without echo.")
    result = gen.generate("Q?", [_chunk("ctx")])
    assert result == "Direct answer without echo."


def test_causal_pipe_called_with_prompt():
    """The mock pipeline must receive the exact assembled prompt string."""
    query = "What is ChromaDB?"
    chunks = [_chunk("ChromaDB is a vector database.")]
    expected_prompt = _build_prompt(query, chunks)

    gen = _make_causal_generator("A vector database.")
    gen.generate(query, chunks)

    gen._pipe.assert_called_once_with(expected_prompt)


def test_causal_empty_context():
    gen = _make_causal_generator("I don't know.")
    result = gen.generate("Q?", [])
    assert isinstance(result, str)


# ── Seq2seq path ──────────────────────────────────────────────────────────────


def test_seq2seq_returns_decoded_answer():
    """Seq2seq path returns the tokenizer-decoded string directly."""
    gen = _make_seq2seq_generator("ChromaDB and Pinecone do.")
    result = gen.generate("Which DBs filter metadata?", [_chunk("ctx")])
    assert result == "ChromaDB and Pinecone do."


def test_seq2seq_no_prompt_stripping():
    """
    Seq2seq output must never be stripped, even if it coincidentally starts
    with the same words as the prompt.
    """
    gen = _make_seq2seq_generator("You are correct, that is the answer.")
    result = gen.generate("Q?", [_chunk("ctx")])
    assert result == "You are correct, that is the answer."


def test_seq2seq_tokenizer_called_with_prompt():
    """Tokenizer must receive the assembled prompt string."""
    query = "What is FAISS?"
    chunks = [_chunk("FAISS is a similarity search library.")]
    expected_prompt = _build_prompt(query, chunks)

    gen = _make_seq2seq_generator("A similarity search library.")
    gen.generate(query, chunks)

    gen._tokenizer.assert_called_once_with(
        expected_prompt,
        return_tensors="pt",
        truncation=True,
        max_length=1024,
    )


def test_seq2seq_model_generate_receives_inputs():
    """model.generate() must be called with the tokenizer's output dict."""
    query = "Q?"
    chunks = [_chunk("ctx")]
    gen = _make_seq2seq_generator("answer")
    gen.generate(query, chunks)

    # tokenizer() returned {"input_ids": mock}, so model.generate gets those kwargs.
    mock_inputs = gen._tokenizer.return_value
    gen._model.generate.assert_called_once_with(
        **mock_inputs,
        max_new_tokens=256,
    )


def test_seq2seq_decode_called_on_first_output():
    """tokenizer.decode() must be called on the first element of model.generate()'s output."""
    gen = _make_seq2seq_generator("decoded answer")
    gen.generate("Q?", [_chunk("ctx")])

    first_output_ids = gen._model.generate.return_value[0]
    gen._tokenizer.decode.assert_called_once_with(
        first_output_ids,
        skip_special_tokens=True,
    )


def test_seq2seq_empty_context():
    gen = _make_seq2seq_generator("Insufficient context.")
    result = gen.generate("Any question?", [])
    assert isinstance(result, str)


# ── Settings integration ──────────────────────────────────────────────────────


def test_settings_generation_model_default():
    """Default generation model must be the lightweight flan-t5-small."""
    from src.config.settings import Settings

    s = Settings()
    assert s.generation_model == "google/flan-t5-small"


def test_settings_generation_max_new_tokens_default():
    from src.config.settings import Settings

    s = Settings()
    assert s.generation_max_new_tokens == 256


def test_settings_generation_max_new_tokens_override(monkeypatch):
    monkeypatch.setenv("GENERATION_MAX_NEW_TOKENS", "128")
    from src.config.settings import Settings

    s = Settings()
    assert s.generation_max_new_tokens == 128
