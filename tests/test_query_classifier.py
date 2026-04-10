"""
Tests for src/classification/query_classifier.py.

All tests are offline — no model inference required.
"""

import pytest

from src.classification.query_classifier import QueryClassifier, QueryType


@pytest.fixture()
def clf():
    return QueryClassifier()


# ── Generic / conversational queries ──────────────────────────────────────────


class TestGenericQueries:
    """Queries that should be classified as generic."""

    @pytest.mark.parametrize(
        "query",
        [
            "hi",
            "Hi",
            "HI",
            "hello",
            "Hello!",
            "hey",
            "Hey there!",
            "howdy",
            "greetings",
            "yo",
            "sup",
        ],
    )
    def test_greetings(self, clf, query):
        assert clf.classify(query) == QueryType.GENERIC

    @pytest.mark.parametrize(
        "query",
        [
            "how are you",
            "How are you?",
            "How are you doing?",
            "how do you do",
            "how's it going",
            "what's up",
            "whats up",
        ],
    )
    def test_status_checks(self, clf, query):
        assert clf.classify(query) == QueryType.GENERIC

    @pytest.mark.parametrize(
        "query",
        [
            "good morning",
            "Good Morning!",
            "good afternoon",
            "good evening",
            "good night",
        ],
    )
    def test_time_of_day(self, clf, query):
        assert clf.classify(query) == QueryType.GENERIC

    @pytest.mark.parametrize(
        "query",
        [
            "thanks",
            "Thank you",
            "thank you very much",
            "thanks a lot",
            "ty",
            "thx",
        ],
    )
    def test_thanks(self, clf, query):
        assert clf.classify(query) == QueryType.GENERIC

    @pytest.mark.parametrize(
        "query",
        [
            "who are you",
            "Who are you?",
            "what are you",
            "what can you do",
        ],
    )
    def test_identity(self, clf, query):
        assert clf.classify(query) == QueryType.GENERIC

    @pytest.mark.parametrize(
        "query",
        [
            "bye",
            "goodbye",
            "see you",
            "see ya",
        ],
    )
    def test_farewells(self, clf, query):
        assert clf.classify(query) == QueryType.GENERIC

    @pytest.mark.parametrize(
        "query",
        [
            "ok",
            "okay",
            "sure",
            "got it",
            "nice",
            "cool",
            "great",
            "awesome",
        ],
    )
    def test_acknowledgements(self, clf, query):
        assert clf.classify(query) == QueryType.GENERIC


# ── Document / domain-specific queries ────────────────────────────────────────


class TestDocumentQueries:
    """Queries that should be classified as document-specific."""

    @pytest.mark.parametrize(
        "query",
        [
            "summarize this PDF",
            "what is ACARec",
            "which databases support metadata filtering",
            "what is in row 4 of the CSV",
            "explain the methods section",
            "what does this HTML page say",
            "give me a summary of the document",
            "what are the key findings",
            "who wrote this paper",
            "what is the main argument",
            "list the authors",
            "what does chapter 2 discuss",
        ],
    )
    def test_document_queries(self, clf, query):
        assert clf.classify(query) == QueryType.DOCUMENT

    @pytest.mark.parametrize(
        "query",
        [
            "what is the revenue for Q3",
            "how many rows are in this CSV",
            "describe the architecture",
            "extract the abstract",
            "compare section 3 and section 4",
        ],
    )
    def test_data_queries(self, clf, query):
        assert clf.classify(query) == QueryType.DOCUMENT


# ── Ambiguous / edge cases ─────────────────────────────────────────────────────


class TestEdgeCases:
    """Edge cases and potentially ambiguous inputs."""

    def test_empty_string_defaults_to_document(self, clf):
        # Empty queries fall through to document (safe default)
        result = clf.classify("")
        assert result == QueryType.DOCUMENT

    def test_single_word_non_greeting(self, clf):
        assert clf.classify("summarize") == QueryType.DOCUMENT

    def test_short_document_query(self, clf):
        # "what is" is short but not a greeting-only phrase
        assert clf.classify("what is") == QueryType.DOCUMENT

    def test_greeting_embedded_in_longer_query(self, clf):
        # "hello, what does section 3 say?" is document-specific
        result = clf.classify("hello what does section 3 say")
        assert result == QueryType.DOCUMENT

    def test_punctuation_stripped(self, clf):
        # Punctuation should not affect classification
        assert clf.classify("hi!!!") == QueryType.GENERIC
        assert clf.classify("hello?") == QueryType.GENERIC

    def test_case_insensitive(self, clf):
        assert clf.classify("HELLO") == QueryType.GENERIC
        assert clf.classify("Hello World What Is In The PDF") == QueryType.DOCUMENT

    def test_query_type_is_string_enum(self, clf):
        result = clf.classify("hi")
        assert result == "generic"
        result2 = clf.classify("summarize the document")
        assert result2 == "document"

    def test_mode_param_accepted(self):
        """Constructor accepts mode param without error."""
        clf = QueryClassifier(mode="heuristic")
        assert clf.classify("hi") == QueryType.GENERIC
