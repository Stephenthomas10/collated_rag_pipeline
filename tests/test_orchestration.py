"""
Tests for src/orchestration/graph.py.

LangGraph and all heavy components (session, generator) are mocked so
these tests run fully offline without downloading any models.
"""

from unittest.mock import MagicMock, patch

import pytest

# ---------------------------------------------------------------------------
# Shared mock fixtures
# ---------------------------------------------------------------------------


class _MockRetriever:
    def retrieve(self, query: str) -> list:
        return [
            {"text": "Document chunk about the topic.", "metadata": {}, "score": 0.9},
            {"text": "Another relevant passage.", "metadata": {}, "score": 0.7},
        ]


class _MockReranker:
    def rerank(self, query, results, top_k=None):
        return results[:top_k] if top_k else results


class _MockSession:
    def __init__(self, chunks=None):
        self._retriever = _MockRetriever()
        self._reranker = _MockReranker()
        self._chunks = chunks or []


class _MockGenerator:
    def generate(self, query, chunks):
        return f"Generated answer for: {query}"


class _MockSettings:
    reranker_enabled = True
    reranker_top_k = 3
    graph_enabled = True
    query_classifier_mode = "heuristic"
    answer_validation_enabled = False
    answer_validation_provider = "groq"
    groq_api_key = ""
    groq_model = "llama-3.1-8b-instant"


# ---------------------------------------------------------------------------
# Node-level unit tests (import nodes directly, no graph compile)
# ---------------------------------------------------------------------------


class TestClassifyQueryNode:
    def test_document_query(self):
        from src.orchestration.graph import _classify_query

        state = _base_state("What is the main argument of this paper?")
        result = _classify_query(state)
        assert result["query_type"] == "document"

    def test_generic_query(self):
        from src.orchestration.graph import _classify_query

        state = _base_state("hello")
        result = _classify_query(state)
        assert result["query_type"] == "generic"

    def test_returns_only_query_type_key(self):
        from src.orchestration.graph import _classify_query

        state = _base_state("hi")
        result = _classify_query(state)
        assert set(result.keys()) == {"query_type"}


class TestAnswerGenericNode:
    def test_returns_answer(self):
        from src.orchestration.graph import _answer_generic

        state = _base_state("hello")
        result = _answer_generic(state)
        assert "answer" in result
        assert isinstance(result["answer"], str)
        assert len(result["answer"]) > 0

    def test_empty_retrieved_chunks(self):
        from src.orchestration.graph import _answer_generic

        state = _base_state("hi")
        result = _answer_generic(state)
        assert result["retrieved_chunks"] == []
        assert result["reranked_chunks"] == []

    def test_retrieval_skipped_flag(self):
        from src.orchestration.graph import _answer_generic

        state = _base_state("thanks")
        result = _answer_generic(state)
        assert result["metadata"].get("retrieval_skipped") is True

    @pytest.mark.parametrize(
        "query,expected_fragment",
        [
            ("hello", "Hello"),
            ("thanks", "welcome"),
            ("goodbye", "oodbye"),
        ],
    )
    def test_greeting_responses(self, query, expected_fragment):
        from src.orchestration.graph import _answer_generic

        state = _base_state(query)
        result = _answer_generic(state)
        assert expected_fragment.lower() in result["answer"].lower()


class TestRetrieveChunksNode:
    def test_retrieves_chunks(self):
        from src.orchestration.graph import _retrieve_chunks

        session = _MockSession()
        state = _base_state("what is this", session=session)
        result = _retrieve_chunks(state)
        assert len(result["retrieved_chunks"]) == 2

    def test_no_session_returns_empty(self):
        from src.orchestration.graph import _retrieve_chunks

        state = _base_state("what is this", session=None)
        result = _retrieve_chunks(state)
        assert result["retrieved_chunks"] == []

    def test_metadata_records_chunk_count(self):
        from src.orchestration.graph import _retrieve_chunks

        session = _MockSession()
        state = _base_state("question", session=session)
        result = _retrieve_chunks(state)
        assert result["metadata"]["chunks_before_rerank"] == 2


class TestRerankChunksNode:
    def test_reranks_chunks(self):
        from src.orchestration.graph import _rerank_chunks

        chunks = [
            {"text": "a", "metadata": {}, "score": 0.9},
            {"text": "b", "metadata": {}, "score": 0.8},
            {"text": "c", "metadata": {}, "score": 0.7},
            {"text": "d", "metadata": {}, "score": 0.6},
        ]
        session = _MockSession()
        settings = _MockSettings()
        settings.reranker_top_k = 2
        state = _base_state("q", session=session, settings=settings)
        state["retrieved_chunks"] = chunks
        result = _rerank_chunks(state)
        # top_k=2 means only 2 chunks returned
        assert len(result["reranked_chunks"]) == 2

    def test_metadata_records_after_count(self):
        from src.orchestration.graph import _rerank_chunks

        chunks = [{"text": "x", "metadata": {}, "score": 0.9}]
        session = _MockSession()
        state = _base_state("q", session=session)
        state["retrieved_chunks"] = chunks
        result = _rerank_chunks(state)
        assert "chunks_after_rerank" in result["metadata"]
        assert result["metadata"]["reranker_used"] is True

    def test_no_chunks_returns_empty(self):
        from src.orchestration.graph import _rerank_chunks

        session = _MockSession()
        state = _base_state("q", session=session)
        state["retrieved_chunks"] = []
        result = _rerank_chunks(state)
        assert result["reranked_chunks"] == []


class TestGenerateAnswerNode:
    def test_generates_with_generator(self):
        from src.orchestration.graph import _generate_answer

        generator = _MockGenerator()
        state = _base_state("what is x", generator=generator)
        state["reranked_chunks"] = [{"text": "context", "metadata": {}}]
        state["generate_mode"] = True
        result = _generate_answer(state)
        assert result["answer"] is not None
        assert "what is x" in result["answer"]

    def test_no_generator_returns_none(self):
        from src.orchestration.graph import _generate_answer

        state = _base_state("q")
        state["reranked_chunks"] = [{"text": "context", "metadata": {}}]
        state["generate_mode"] = True
        state["generator"] = None
        result = _generate_answer(state)
        assert result["answer"] is None

    def test_retrieval_only_mode_returns_none(self):
        from src.orchestration.graph import _generate_answer

        state = _base_state("q", generator=_MockGenerator())
        state["reranked_chunks"] = [{"text": "context", "metadata": {}}]
        state["generate_mode"] = False
        result = _generate_answer(state)
        assert result["answer"] is None

    def test_no_chunks_returns_no_content_message(self):
        from src.orchestration.graph import _generate_answer

        state = _base_state("q", generator=_MockGenerator())
        state["reranked_chunks"] = []
        state["generate_mode"] = True
        result = _generate_answer(state)
        assert "No relevant content" in result["answer"]


class TestComputeTokensNode:
    def test_returns_token_usage_dict(self):
        from src.orchestration.graph import _compute_tokens

        state = _base_state("hello world")
        state["reranked_chunks"] = [{"text": "some chunk text", "metadata": {}}]
        state["answer"] = "The answer is here."
        result = _compute_tokens(state)
        usage = result["token_usage"]
        assert "query_tokens" in usage
        assert "context_tokens" in usage
        assert "answer_tokens" in usage
        assert "total_tokens" in usage
        assert "chunk_token_counts" in usage

    def test_query_tokens_positive(self):
        from src.orchestration.graph import _compute_tokens

        state = _base_state("what is ACARec")
        state["reranked_chunks"] = []
        state["answer"] = None
        result = _compute_tokens(state)
        assert result["token_usage"]["query_tokens"] > 0

    def test_total_equals_sum(self):
        from src.orchestration.graph import _compute_tokens

        state = _base_state("query text")
        state["reranked_chunks"] = [{"text": "chunk content here", "metadata": {}}]
        state["answer"] = "answer text"
        result = _compute_tokens(state)
        u = result["token_usage"]
        assert (
            u["total_tokens"]
            == u["query_tokens"] + u["context_tokens"] + u["answer_tokens"]
        )


class TestValidateAnswerNode:
    def test_skips_on_empty_answer(self):
        from src.orchestration.graph import _validate_answer

        state = _base_state("q")
        state["answer"] = None
        state["reranked_chunks"] = [{"text": "ctx", "metadata": {}}]
        result = _validate_answer(state)
        assert result == {}

    def test_skips_on_empty_chunks(self):
        from src.orchestration.graph import _validate_answer

        state = _base_state("q")
        state["answer"] = "some answer"
        state["reranked_chunks"] = []
        result = _validate_answer(state)
        assert result == {}

    def test_missing_groq_key_returns_error_metadata(self):
        """When Groq key is missing, validation fails gracefully."""
        from src.orchestration.graph import _validate_answer

        settings = _MockSettings()
        settings.answer_validation_enabled = True
        settings.groq_api_key = ""  # missing key

        state = _base_state("q", settings=settings)
        state["answer"] = "draft answer"
        state["reranked_chunks"] = [{"text": "ctx", "metadata": {}}]
        result = _validate_answer(state)
        # Should not raise; should return error metadata
        assert result.get("metadata", {}).get("validation_used") is False

    def test_successful_validation_updates_answer(self):
        """With a valid mock Groq client, validation replaces the answer."""

        from src.orchestration.graph import _validate_answer

        settings = _MockSettings()
        settings.answer_validation_enabled = True
        settings.groq_api_key = "gsk_test"  # pragma: allowlist secret

        mock_validator = MagicMock()
        mock_validator.validate.return_value = "Validated and improved answer."

        state = _base_state("q", settings=settings)
        state["answer"] = "Draft answer."
        state["reranked_chunks"] = [{"text": "ctx", "metadata": {}}]

        with patch(
            "src.generation.validator.AnswerValidator", return_value=mock_validator
        ):
            result = _validate_answer(state)

        assert result["answer"] == "Validated and improved answer."
        assert result["metadata"]["validation_used"] is True

    def test_validation_unchanged_reports_not_changed(self):
        """When validated answer equals original, validation_changed is False."""

        from src.orchestration.graph import _validate_answer

        settings = _MockSettings()
        settings.answer_validation_enabled = True
        settings.groq_api_key = "gsk_test"  # pragma: allowlist secret

        mock_validator = MagicMock()
        mock_validator.validate.return_value = "Same answer."  # unchanged

        state = _base_state("q", settings=settings)
        state["answer"] = "Same answer."
        state["reranked_chunks"] = [{"text": "ctx", "metadata": {}}]

        with patch(
            "src.generation.validator.AnswerValidator", return_value=mock_validator
        ):
            result = _validate_answer(state)

        assert result["metadata"]["validation_changed"] is False


class TestRouteAfterGenerate:
    def test_no_validation_routes_to_compute_tokens(self):
        from src.orchestration.graph import _route_after_generate

        state = _base_state("what is this")
        state["query_type"] = "document"
        state["answer"] = "some answer"
        state["reranked_chunks"] = [{"text": "ctx", "metadata": {}}]
        # _MockSettings.answer_validation_enabled = False
        assert _route_after_generate(state) == "compute_tokens"

    def test_validation_enabled_routes_to_validate(self):
        from src.orchestration.graph import _route_after_generate

        settings = _MockSettings()
        settings.answer_validation_enabled = True

        state = _base_state("what is this", settings=settings)
        state["query_type"] = "document"
        state["answer"] = "some answer"
        state["reranked_chunks"] = [{"text": "ctx", "metadata": {}}]
        assert _route_after_generate(state) == "validate_answer"

    def test_generic_query_always_skips_validation(self):
        from src.orchestration.graph import _route_after_generate

        settings = _MockSettings()
        settings.answer_validation_enabled = True

        state = _base_state("hi", settings=settings)
        state["query_type"] = "generic"
        state["answer"] = "Hello!"
        state["reranked_chunks"] = []
        assert _route_after_generate(state) == "compute_tokens"

    def test_no_answer_skips_validation(self):
        from src.orchestration.graph import _route_after_generate

        settings = _MockSettings()
        settings.answer_validation_enabled = True

        state = _base_state("q", settings=settings)
        state["query_type"] = "document"
        state["answer"] = None
        state["reranked_chunks"] = [{"text": "ctx"}]
        assert _route_after_generate(state) == "compute_tokens"


class TestComputeTokensGroqUsage:
    def test_groq_api_usage_overrides_answer_tokens(self):
        """When groq_api_usage is in metadata, use completion_tokens for answer."""
        from src.orchestration.graph import _compute_tokens

        state = _base_state("query text")
        state["reranked_chunks"] = [{"text": "chunk", "metadata": {}}]
        state["answer"] = "answer"
        state["metadata"] = {"groq_api_usage": {"completion_tokens": 99}}
        result = _compute_tokens(state)
        assert result["token_usage"]["answer_tokens"] == 99

    def test_no_groq_usage_uses_tiktoken(self):
        """Without Groq usage metadata, tiktoken counts are used."""
        from src.orchestration.graph import _compute_tokens

        state = _base_state("what is this")
        state["reranked_chunks"] = [{"text": "some context here", "metadata": {}}]
        state["answer"] = "the answer"
        state["metadata"] = {}
        result = _compute_tokens(state)
        assert result["token_usage"]["answer_tokens"] > 0


class TestGenerateAnswerProvider:
    def test_provider_metadata_set_for_groq(self):
        from src.orchestration.graph import _generate_answer

        class _GroqLikeMock:
            provider = "groq"
            last_usage = {
                "prompt_tokens": 10,
                "completion_tokens": 5,
                "total_tokens": 15,
            }

            def generate(self, query, chunks):
                return "groq answer"

        state = _base_state("q", generator=_GroqLikeMock())
        state["reranked_chunks"] = [{"text": "ctx", "metadata": {}}]
        state["generate_mode"] = True
        result = _generate_answer(state)
        assert result["metadata"]["provider"] == "groq"
        assert result["metadata"]["groq_api_usage"]["completion_tokens"] == 5

    def test_provider_metadata_set_for_hf(self):
        from src.orchestration.graph import _generate_answer

        class _HFLikeMock:
            provider = "huggingface"

            def generate(self, query, chunks):
                return "hf answer"

        state = _base_state("q", generator=_HFLikeMock())
        state["reranked_chunks"] = [{"text": "ctx", "metadata": {}}]
        state["generate_mode"] = True
        result = _generate_answer(state)
        assert result["metadata"]["provider"] == "huggingface"


class TestRouting:
    def test_generic_routes_to_answer_generic(self):
        from src.orchestration.graph import _route_query

        state = _base_state("hi")
        state["query_type"] = "generic"
        assert _route_query(state) == "answer_generic"

    def test_document_routes_to_retrieve_chunks(self):
        from src.orchestration.graph import _route_query

        state = _base_state("summarize the document")
        state["query_type"] = "document"
        assert _route_query(state) == "retrieve_chunks"


# ---------------------------------------------------------------------------
# Full graph integration tests
# ---------------------------------------------------------------------------


class TestRunRagGraph:
    def test_generic_query_no_retrieval(self):
        from src.orchestration.graph import run_rag_graph

        session = _MockSession()
        settings = _MockSettings()
        result = run_rag_graph(
            query="hello",
            session=session,
            settings=settings,
            generator=None,
            generate_mode=False,
        )
        assert result["query_type"] == "generic"
        assert result["retrieved_chunks"] == []
        assert result["reranked_chunks"] == []
        assert result["answer"] is not None  # canned greeting response
        assert result["metadata"].get("retrieval_skipped") is True

    def test_document_query_retrieves_and_reranks(self):
        from src.orchestration.graph import run_rag_graph

        session = _MockSession()
        settings = _MockSettings()
        result = run_rag_graph(
            query="what is in this document",
            session=session,
            settings=settings,
            generator=None,
            generate_mode=False,
        )
        assert result["query_type"] == "document"
        assert len(result["retrieved_chunks"]) > 0
        assert result["metadata"].get("chunks_before_rerank", 0) > 0

    def test_document_query_with_generation(self):
        from src.orchestration.graph import run_rag_graph

        session = _MockSession()
        settings = _MockSettings()
        generator = _MockGenerator()
        result = run_rag_graph(
            query="explain the main concept",
            session=session,
            settings=settings,
            generator=generator,
            generate_mode=True,
        )
        assert result["query_type"] == "document"
        assert result["answer"] is not None
        assert "explain the main concept" in result["answer"]

    def test_token_usage_populated(self):
        from src.orchestration.graph import run_rag_graph

        result = run_rag_graph(
            query="what is the summary",
            session=_MockSession(),
            settings=_MockSettings(),
            generator=_MockGenerator(),
            generate_mode=True,
        )
        u = result["token_usage"]
        assert u["query_tokens"] > 0
        assert u["total_tokens"] > 0

    def test_retrieval_only_mode_answer_is_none(self):
        from src.orchestration.graph import run_rag_graph

        result = run_rag_graph(
            query="what does section 2 say",
            session=_MockSession(),
            settings=_MockSettings(),
            generator=None,
            generate_mode=False,
        )
        # generate_mode=False → answer should be None
        assert result["answer"] is None

    def test_graph_cached_across_calls(self):
        """build_rag_graph() result is module-cached; second call is same object."""
        from src.orchestration import graph as graph_module

        graph_module._GRAPH = None  # reset cache
        from src.orchestration.graph import run_rag_graph

        run_rag_graph("hi", _MockSession(), _MockSettings())
        first = graph_module._GRAPH
        run_rag_graph("hello", _MockSession(), _MockSettings())
        second = graph_module._GRAPH
        assert first is second


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _base_state(
    query: str,
    session=None,
    generator=None,
    settings=None,
) -> dict:
    """Return a minimal GraphState dict for node-level tests."""
    return {
        "query": query,
        "query_type": "",
        "settings": settings or _MockSettings(),
        "session": session,
        "generator": generator,
        "generate_mode": True,
        "retrieved_chunks": [],
        "reranked_chunks": [],
        "answer": None,
        "token_usage": {},
        "metadata": {},
    }
