"""
Tests for src/utils/token_counter.py.

All tests are offline.  tiktoken is mocked when unavailable so the
fallback path is also exercised.
"""

from unittest.mock import patch

from src.utils.token_counter import TokenCounter, TokenUsage

# ── Helpers ────────────────────────────────────────────────────────────────────


def _make_chunk(text: str) -> dict:
    return {"text": text, "metadata": {}, "score": 0.9}


# ── TokenCounter.count ─────────────────────────────────────────────────────────


class TestCount:
    def test_empty_string_returns_zero(self):
        counter = TokenCounter()
        assert counter.count("") == 0

    def test_non_empty_string_positive(self):
        counter = TokenCounter()
        assert counter.count("hello world") > 0

    def test_whitespace_fallback(self):
        """When tiktoken is absent, count falls back to whitespace split."""
        with patch.dict("sys.modules", {"tiktoken": None}):
            counter = TokenCounter()
            counter._encoder = None  # force fallback
            assert counter.count("hello world foo") == 3

    def test_longer_text_more_tokens(self):
        counter = TokenCounter()
        short = counter.count("hello")
        long = counter.count(
            "hello world this is a much longer sentence with many more words"
        )
        assert long > short


# ── TokenCounter.count_usage ───────────────────────────────────────────────────


class TestCountUsage:
    def test_returns_token_usage_instance(self):
        counter = TokenCounter()
        usage = counter.count_usage("query", [], None)
        assert isinstance(usage, TokenUsage)

    def test_no_chunks_no_answer(self):
        counter = TokenCounter()
        usage = counter.count_usage("hello world", [], None)
        assert usage.query_tokens > 0
        assert usage.chunk_token_counts == []
        assert usage.context_tokens == 0
        assert usage.answer_tokens == 0
        assert usage.total_tokens == usage.query_tokens

    def test_with_chunks(self):
        counter = TokenCounter()
        chunks = [_make_chunk("chunk one text"), _make_chunk("chunk two text")]
        usage = counter.count_usage("what is this", chunks, None)

        assert len(usage.chunk_token_counts) == 2
        assert usage.context_tokens == sum(usage.chunk_token_counts)
        assert all(c > 0 for c in usage.chunk_token_counts)

    def test_with_answer(self):
        counter = TokenCounter()
        chunks = [_make_chunk("some context")]
        usage = counter.count_usage("query", chunks, "This is the answer.")

        assert usage.answer_tokens > 0
        assert usage.total_tokens == (
            usage.query_tokens + usage.context_tokens + usage.answer_tokens
        )

    def test_total_is_sum_of_parts(self):
        counter = TokenCounter()
        chunks = [_make_chunk("a"), _make_chunk("b")]
        usage = counter.count_usage("q", chunks, "answer text")
        assert usage.total_tokens == (
            usage.query_tokens + usage.context_tokens + usage.answer_tokens
        )

    def test_chunk_without_text_key(self):
        """Chunks missing 'text' key should contribute 0 tokens."""
        counter = TokenCounter()
        usage = counter.count_usage("q", [{}], None)
        assert usage.chunk_token_counts == [0]
        assert usage.context_tokens == 0

    def test_none_answer_gives_zero_answer_tokens(self):
        counter = TokenCounter()
        usage = counter.count_usage("q", [], None)
        assert usage.answer_tokens == 0

    def test_empty_answer_gives_zero_answer_tokens(self):
        counter = TokenCounter()
        usage = counter.count_usage("q", [], "")
        assert usage.answer_tokens == 0

    def test_per_chunk_counts_match_individual_counts(self):
        counter = TokenCounter()
        texts = ["first chunk here", "second chunk with more words than the first"]
        chunks = [_make_chunk(t) for t in texts]
        usage = counter.count_usage("query", chunks, None)

        for i, text in enumerate(texts):
            assert usage.chunk_token_counts[i] == counter.count(text)


# ── TokenUsage dataclass ───────────────────────────────────────────────────────


class TestTokenUsage:
    def test_default_values(self):
        usage = TokenUsage(query_tokens=5)
        assert usage.chunk_token_counts == []
        assert usage.context_tokens == 0
        assert usage.answer_tokens == 0
        assert usage.total_tokens == 0

    def test_all_fields(self):
        usage = TokenUsage(
            query_tokens=10,
            chunk_token_counts=[50, 60],
            context_tokens=110,
            answer_tokens=30,
            total_tokens=150,
        )
        assert usage.query_tokens == 10
        assert usage.context_tokens == 110
        assert usage.total_tokens == 150
