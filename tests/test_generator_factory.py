"""
Tests for src/generation/factory.py.

All tests are offline — providers are mocked so no model downloads or API
calls occur.
"""

from unittest.mock import MagicMock, patch

import pytest

# ---------------------------------------------------------------------------
# Shared mock settings
# ---------------------------------------------------------------------------


class _HFSettings:
    llm_provider = "huggingface"
    generation_model = "google/flan-t5-small"
    generation_max_new_tokens = 256
    groq_api_key = ""
    groq_model = "llama-3.1-8b-instant"
    answer_validation_enabled = False
    answer_validation_provider = "groq"


class _GroqSettings:
    llm_provider = "groq"
    generation_model = "google/flan-t5-small"  # unused in groq path
    generation_max_new_tokens = 256
    groq_api_key = "gsk_test_key_abc123"  # pragma: allowlist secret
    groq_model = "llama-3.1-8b-instant"
    answer_validation_enabled = False
    answer_validation_provider = "groq"


class _ValidationSettings(_GroqSettings):
    answer_validation_enabled = True
    answer_validation_provider = "groq"


class _NoKeyGroqSettings(_GroqSettings):
    groq_api_key = ""


# ---------------------------------------------------------------------------
# make_generator
# ---------------------------------------------------------------------------


class TestMakeGenerator:
    def test_huggingface_provider_creates_hf_generator(self):
        from src.generation.factory import make_generator
        from src.generation.generator import HuggingFaceGenerator

        with patch.object(HuggingFaceGenerator, "__init__", return_value=None):
            gen = make_generator(_HFSettings())
        assert isinstance(gen, HuggingFaceGenerator)

    def test_groq_provider_creates_groq_generator(self):
        from src.generation.factory import make_generator
        from src.generation.groq_generator import GroqGenerator

        mock_client = MagicMock()
        with patch("src.generation.groq_generator.Groq", return_value=mock_client):
            gen = make_generator(_GroqSettings())
        assert isinstance(gen, GroqGenerator)

    def test_unknown_provider_raises_value_error(self):
        from src.generation.factory import make_generator

        class _BadSettings(_HFSettings):
            llm_provider = "openai"

        with pytest.raises(ValueError, match="Unknown LLM provider"):
            make_generator(_BadSettings())

    def test_groq_missing_key_raises_at_generator_construction(self):
        """GroqGenerator.__init__ raises if key is empty."""
        from src.generation.factory import make_generator

        mock_client = MagicMock()
        with patch("src.generation.groq_generator.Groq", return_value=mock_client):
            with pytest.raises(ValueError, match="GROQ_API_KEY"):
                make_generator(_NoKeyGroqSettings())

    def test_hf_provider_passes_model_name(self):
        from src.generation.factory import make_generator
        from src.generation.generator import HuggingFaceGenerator

        captured: list = []

        def _fake_init(self, model_name, **kwargs):
            captured.append(model_name)

        with patch.object(HuggingFaceGenerator, "__init__", _fake_init):
            make_generator(_HFSettings())

        assert captured[0] == "google/flan-t5-small"

    def test_groq_provider_passes_model_name(self):
        from src.generation.factory import make_generator
        from src.generation.groq_generator import GroqGenerator

        captured: list = []

        def _fake_init(self, api_key, model="llama-3.1-8b-instant", **kwargs):
            captured.append(model)
            self._model = model
            self._max_tokens = 256
            self._timeout = 30.0
            self.last_usage = {}
            self._client = MagicMock()

        with patch.object(GroqGenerator, "__init__", _fake_init):
            make_generator(_GroqSettings())

        assert captured[0] == "llama-3.1-8b-instant"


# ---------------------------------------------------------------------------
# make_validator
# ---------------------------------------------------------------------------


class TestMakeValidator:
    def test_validation_disabled_returns_none(self):
        from src.generation.factory import make_validator

        assert make_validator(_HFSettings()) is None

    def test_validation_enabled_returns_validator(self):
        from src.generation.factory import make_validator
        from src.generation.validator import AnswerValidator

        mock_client = MagicMock()
        with patch("src.generation.validator.Groq", return_value=mock_client):
            v = make_validator(_ValidationSettings())

        assert isinstance(v, AnswerValidator)

    def test_validation_unknown_provider_raises(self):
        from src.generation.factory import make_validator

        class _BadProvider(_ValidationSettings):
            answer_validation_provider = "openai"

        with pytest.raises(ValueError, match="Unknown validation provider"):
            make_validator(_BadProvider())

    def test_validation_missing_groq_key_raises(self):
        from src.generation.factory import make_validator

        class _NoKey(_ValidationSettings):
            groq_api_key = ""

        mock_client = MagicMock()
        with patch("src.generation.validator.Groq", return_value=mock_client):
            with pytest.raises(ValueError, match="GROQ_API_KEY"):
                make_validator(_NoKey())


# ---------------------------------------------------------------------------
# Config validation (settings-level)
# ---------------------------------------------------------------------------


class TestSettingsValidation:
    def test_valid_huggingface_provider_accepted(self):
        from src.config.settings import Settings

        s = Settings(llm_provider="huggingface")
        assert s.llm_provider == "huggingface"

    def test_valid_groq_provider_accepted(self):
        from src.config.settings import Settings

        s = Settings(llm_provider="groq", groq_api_key="gsk_test")
        assert s.llm_provider == "groq"

    def test_invalid_provider_raises(self):
        from pydantic import ValidationError

        from src.config.settings import Settings

        with pytest.raises(ValidationError, match="llm_provider"):
            Settings(llm_provider="openai")

    def test_provider_normalised_to_lowercase(self):
        from src.config.settings import Settings

        s = Settings(llm_provider="HuggingFace")
        assert s.llm_provider == "huggingface"

    def test_groq_model_default(self):
        from src.config.settings import Settings

        s = Settings()
        assert s.groq_model == "llama-3.1-8b-instant"

    def test_validation_disabled_by_default(self):
        from src.config.settings import Settings

        s = Settings()
        assert s.answer_validation_enabled is False

    def test_validation_provider_normalised(self):
        from src.config.settings import Settings

        s = Settings(answer_validation_provider="GROQ")
        assert s.answer_validation_provider == "groq"

    def test_invalid_validation_provider_raises(self):
        from pydantic import ValidationError

        from src.config.settings import Settings

        with pytest.raises(ValidationError, match="answer_validation_provider"):
            Settings(answer_validation_provider="openai")
