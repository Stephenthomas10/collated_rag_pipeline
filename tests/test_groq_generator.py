"""
Tests for src/generation/groq_generator.py and src/generation/validator.py.

All tests are fully offline — no real Groq API calls are made.
The ``groq`` SDK is patched at the module level so tests run without network
access and without a valid API key.
"""

from unittest.mock import MagicMock, patch

import pytest

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_groq_response(
    content: str, prompt_tokens: int = 10, completion_tokens: int = 5
):
    """Build a minimal mock Groq API response."""
    choice = MagicMock()
    choice.message.content = content

    usage = MagicMock()
    usage.prompt_tokens = prompt_tokens
    usage.completion_tokens = completion_tokens
    usage.total_tokens = prompt_tokens + completion_tokens

    response = MagicMock()
    response.choices = [choice]
    response.usage = usage
    return response


def _make_chunk(text: str) -> dict:
    return {"text": text, "metadata": {"source_path": "test.pdf"}, "score": 0.9}


# ---------------------------------------------------------------------------
# GroqGenerator — construction
# ---------------------------------------------------------------------------


class TestGroqGeneratorInit:
    def test_missing_api_key_raises_value_error(self):
        from src.generation.groq_generator import GroqGenerator

        with pytest.raises(ValueError, match="GROQ_API_KEY"):
            GroqGenerator(api_key="")

    def test_blank_api_key_raises_value_error(self):
        from src.generation.groq_generator import GroqGenerator

        with pytest.raises(ValueError, match="GROQ_API_KEY"):
            GroqGenerator(api_key="   ")

    def test_missing_groq_package_raises_runtime_error(self):
        """When Groq is None (package absent), RuntimeError is raised."""
        import src.generation.groq_generator as mod

        original = mod.Groq
        try:
            mod.Groq = None  # simulate missing package
            with pytest.raises(RuntimeError, match="groq is not installed"):
                mod.GroqGenerator(api_key="gsk_test")  # pragma: allowlist secret
        finally:
            mod.Groq = original

    def test_valid_key_creates_instance(self):
        from src.generation.groq_generator import GroqGenerator

        with patch("src.generation.groq_generator.Groq"):
            gen = GroqGenerator(api_key="gsk_test_key")
            assert gen is not None

    def test_model_name_property(self):
        from src.generation.groq_generator import GroqGenerator

        with patch("src.generation.groq_generator.Groq"):
            gen = GroqGenerator(api_key="gsk_test", model="llama-3.1-8b-instant")
            assert gen.model_name == "llama-3.1-8b-instant"

    def test_provider_property(self):
        from src.generation.groq_generator import GroqGenerator

        with patch("src.generation.groq_generator.Groq"):
            gen = GroqGenerator(api_key="gsk_test")
            assert gen.provider == "groq"


# ---------------------------------------------------------------------------
# GroqGenerator — generate()
# ---------------------------------------------------------------------------


class TestGroqGeneratorGenerate:
    def _make_gen(self, model: str = "llama-3.1-8b-instant"):
        from src.generation.groq_generator import GroqGenerator

        mock_client = MagicMock()
        with patch("src.generation.groq_generator.Groq", return_value=mock_client):
            gen = GroqGenerator(api_key="gsk_test", model=model)
        gen._client = mock_client
        return gen

    def test_generate_returns_string(self):
        gen = self._make_gen()
        gen._client.chat.completions.create.return_value = _make_groq_response(
            "The answer is 42."
        )
        result = gen.generate("what is the answer", [_make_chunk("context text")])
        assert isinstance(result, str)
        assert result == "The answer is 42."

    def test_generate_calls_api_with_correct_model(self):
        gen = self._make_gen(model="llama-3.3-70b-versatile")
        gen._client.chat.completions.create.return_value = _make_groq_response("ok")
        gen.generate("q", [_make_chunk("c")])
        call_kwargs = gen._client.chat.completions.create.call_args[1]
        assert call_kwargs["model"] == "llama-3.3-70b-versatile"

    def test_generate_sends_user_message(self):
        gen = self._make_gen()
        gen._client.chat.completions.create.return_value = _make_groq_response("ans")
        gen.generate("test question", [_make_chunk("ctx")])
        messages = gen._client.chat.completions.create.call_args[1]["messages"]
        assert len(messages) == 1
        assert messages[0]["role"] == "user"
        assert "test question" in messages[0]["content"]

    def test_generate_strips_whitespace(self):
        gen = self._make_gen()
        gen._client.chat.completions.create.return_value = _make_groq_response(
            "  answer with spaces  "
        )
        result = gen.generate("q", [_make_chunk("c")])
        assert result == "answer with spaces"

    def test_last_usage_populated_after_generate(self):
        gen = self._make_gen()
        gen._client.chat.completions.create.return_value = _make_groq_response(
            "answer", prompt_tokens=20, completion_tokens=8
        )
        gen.generate("q", [_make_chunk("c")])
        assert gen.last_usage["prompt_tokens"] == 20
        assert gen.last_usage["completion_tokens"] == 8
        assert gen.last_usage["total_tokens"] == 28

    def test_last_usage_empty_when_no_usage_attr(self):
        gen = self._make_gen()
        response = MagicMock()
        response.choices = [MagicMock()]
        response.choices[0].message.content = "ans"
        response.usage = None
        gen._client.chat.completions.create.return_value = response
        gen.generate("q", [_make_chunk("c")])
        assert gen.last_usage == {}

    def test_generate_uses_build_prompt(self):
        """The Groq prompt must contain the context chunk text."""
        gen = self._make_gen()
        gen._client.chat.completions.create.return_value = _make_groq_response("ans")
        gen.generate("my question", [_make_chunk("special context XYZ")])
        messages = gen._client.chat.completions.create.call_args[1]["messages"]
        assert "special context XYZ" in messages[0]["content"]

    def test_api_error_propagates(self):
        gen = self._make_gen()
        gen._client.chat.completions.create.side_effect = RuntimeError("API down")
        with pytest.raises(RuntimeError, match="API down"):
            gen.generate("q", [_make_chunk("c")])


# ---------------------------------------------------------------------------
# AnswerValidator — construction
# ---------------------------------------------------------------------------


class TestAnswerValidatorInit:
    def test_missing_api_key_raises_value_error(self):
        from src.generation.validator import AnswerValidator

        with pytest.raises(ValueError, match="GROQ_API_KEY"):
            AnswerValidator(api_key="")

    def test_valid_key_creates_instance(self):
        from src.generation.validator import AnswerValidator

        with patch("src.generation.validator.Groq"):
            v = AnswerValidator(api_key="gsk_test")
            assert v is not None


# ---------------------------------------------------------------------------
# AnswerValidator — validate()
# ---------------------------------------------------------------------------


class TestAnswerValidatorValidate:
    def _make_validator(self):
        from src.generation.validator import AnswerValidator

        mock_client = MagicMock()
        with patch("src.generation.validator.Groq", return_value=mock_client):
            v = AnswerValidator(api_key="gsk_test")
        v._client = mock_client
        return v

    def test_validate_returns_string(self):
        v = self._make_validator()
        v._client.chat.completions.create.return_value = _make_groq_response(
            "Validated answer."
        )
        result = v.validate("q", [_make_chunk("ctx")], "Draft answer.")
        assert isinstance(result, str)
        assert result == "Validated answer."

    def test_empty_draft_returns_unchanged(self):
        v = self._make_validator()
        result = v.validate("q", [_make_chunk("ctx")], "")
        assert result == ""
        v._client.chat.completions.create.assert_not_called()

    def test_none_draft_returns_unchanged(self):
        # validate() receives str; test with whitespace-only
        v = self._make_validator()
        result = v.validate("q", [_make_chunk("ctx")], "   ")
        assert result == "   "

    def test_api_failure_returns_original(self):
        v = self._make_validator()
        v._client.chat.completions.create.side_effect = RuntimeError("timeout")
        original = "Original answer text."
        result = v.validate("q", [_make_chunk("ctx")], original)
        assert result == original

    def test_empty_api_response_returns_original(self):
        v = self._make_validator()
        v._client.chat.completions.create.return_value = _make_groq_response("")
        original = "Original answer."
        result = v.validate("q", [_make_chunk("ctx")], original)
        assert result == original

    def test_validation_prompt_contains_draft_answer(self):
        v = self._make_validator()
        v._client.chat.completions.create.return_value = _make_groq_response("ok")
        v.validate("question", [_make_chunk("context")], "draft answer here")
        messages = v._client.chat.completions.create.call_args[1]["messages"]
        full_prompt = " ".join(m["content"] for m in messages)
        assert "draft answer here" in full_prompt

    def test_validation_prompt_contains_context(self):
        v = self._make_validator()
        v._client.chat.completions.create.return_value = _make_groq_response("ok")
        v.validate("q", [_make_chunk("unique_chunk_xyz")], "draft")
        messages = v._client.chat.completions.create.call_args[1]["messages"]
        full_prompt = " ".join(m["content"] for m in messages)
        assert "unique_chunk_xyz" in full_prompt

    def test_model_name_property(self):
        from src.generation.validator import AnswerValidator

        with patch("src.generation.validator.Groq"):
            v = AnswerValidator(api_key="gsk_test", model="custom-model")
            assert v.model_name == "custom-model"
