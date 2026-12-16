"""M3.1 Clarification Agent Tests.

Tests for enhanced clarification detection including:
  - Ambiguous queries
  - Incomplete queries
  - Multi-part queries
  - Context-dependent queries
  - Follow-up resolution using conversation history
"""
import pytest

from app.agents.clarification import ClarificationAgent


class TestBasicClarification:
    """Test basic clarification detection."""

    def test_generic_query_requires_clarification(self):
        """Generic queries like 'tell me more' require clarification."""
        agent = ClarificationAgent()

        generic_queries = [
            "tell me more",
            "explain this",
            "what about it",
            "show me",
            "give me",
        ]

        for query in generic_queries:
            required, question = agent.analyze(query, [])
            assert required is True
            assert question is not None
            assert "specify" in question.lower() or "clarify" in question.lower()

    def test_unresolved_reference_without_history(self):
        """Unresolved pronouns without history require clarification."""
        agent = ClarificationAgent()

        queries = [
            "What is it?",
            "Tell me about that",
            "Show me those",
        ]

        for query in queries:
            required, question = agent.analyze(query, [])
            assert required is True
            assert "reference" in question.lower()

        # Exception: "How does this work?" has implicit context (action verb)
        required, question = agent.analyze("How does this work?", [])
        assert required is False

    def test_specific_query_no_clarification(self):
        """Specific queries don't require clarification."""
        agent = ClarificationAgent()

        queries = [
            "What is the annual leave policy?",
            "How do I reset my password?",
            "Compare Python and Java performance",
            "List all available programming languages",
        ]

        for query in queries:
            required, question = agent.analyze(query, [])
            assert required is False
            assert question is None


class TestIncompleteQueries:
    """Test detection of incomplete queries."""

    def test_incomplete_comparison(self):
        """Incomplete comparison queries require clarification."""
        agent = ClarificationAgent()

        queries = [
            "Compare Python and",
            "What's the difference between A and",
            "Which is better: Java or",
        ]

        for query in queries:
            required, question = agent.analyze(query, [])
            assert required is True
            assert "incomplete" in question.lower() or "specify" in question.lower()

    def test_missing_context_patterns(self):
        """Queries with missing context require clarification (very short only)."""
        agent = ClarificationAgent()

        queries = [
            "What is the",  # 3 words, incomplete
            "How do",  # 2 words, incomplete
            "Where",  # 1 word, incomplete
        ]

        for query in queries:
            required, question = agent.analyze(query, [])
            assert required is True
            assert question is not None

        # Longer phrases allowed even if they match patterns
        required, _ = agent.analyze("Tell me about the annual leave policy", [])
        assert required is False  # Long enough to have context


class TestConversationHistory:
    """Test clarification resolution using conversation history."""

    def test_reference_resolved_by_history(self):
        """Pronouns resolved by conversation history don't require clarification."""
        agent = ClarificationAgent()

        history = [
            {"role": "user", "content": "What is the annual leave policy?"},
            {"role": "assistant", "content": "The annual leave policy provides 15 days..."},
        ]

        followup_queries = [
            "Tell me more about it",
            "What about that policy?",
            "How does this work?",
        ]

        for query in followup_queries:
            required, question = agent.analyze(query, history)
            assert required is False
            assert question is None

    def test_explicit_followup_resolved(self):
        """Explicit follow-ups with history don't require clarification."""
        agent = ClarificationAgent()

        history = [
            {"role": "user", "content": "What programming languages are supported?"},
            {"role": "assistant", "content": "Python, Java, and JavaScript are supported..."},
        ]

        followups = [
            "Also tell me about Python features",
            "What about the same for Java?",
            "Related to that, how about JavaScript?",
        ]

        for query in followups:
            required, question = agent.analyze(query, history)
            assert required is False

    def test_word_overlap_indicates_continuation(self):
        """Significant word overlap with history indicates continuation."""
        agent = ClarificationAgent()

        history = [
            {"role": "user", "content": "What are the annual leave policy details?"},
            {"role": "assistant", "content": "Annual leave provides 15 paid days per year..."},
        ]

        # Query shares words: annual, leave, policy
        query = "What are the annual leave accrual rates?"
        required, question = agent.analyze(query, history)

        # Should resolve due to word overlap
        assert required is False


class TestDocumentContext:
    """Test clarification with document context."""

    def test_clarification_includes_document_names(self):
        """Clarification questions include selected document names."""
        agent = ClarificationAgent()

        document_context = {
            "selected_documents": ["HR_Policy.pdf", "IT_Support_Guide.docx"]
        }

        required, question = agent.analyze("What is it?", [], document_context)

        assert required is True
        assert "HR_Policy.pdf" in question
        assert "IT_Support_Guide.docx" in question

    def test_no_document_context_generic_message(self):
        """Without document context, generic clarification is provided."""
        agent = ClarificationAgent()

        required, question = agent.analyze("Tell me more", [])

        assert required is True
        assert question is not None
        # Should not contain specific document names
        assert ".pdf" not in question
        assert ".docx" not in question


class TestEdgeCases:
    """Test edge cases and boundary conditions."""

    def test_empty_history_allows_new_conversation(self):
        """Empty history doesn't prevent new conversations."""
        agent = ClarificationAgent()

        query = "What is the company vacation policy?"
        required, question = agent.analyze(query, [])

        assert required is False

    def test_long_pronoun_query_allowed(self):
        """Long queries with pronouns aren't flagged (likely have context)."""
        agent = ClarificationAgent()

        query = "Can you explain how this annual leave policy works and what it means for new employees?"
        required, question = agent.analyze(query, [])

        # Should not require clarification (12+ words provides context)
        assert required is False

    def test_short_clear_query_no_clarification(self):
        """Short but clear queries don't require clarification."""
        agent = ClarificationAgent()

        queries = [
            "Annual leave?",
            "Password reset",
            "VPN setup",
        ]

        for query in queries:
            required, question = agent.analyze(query, [])
            # These are brief but specific
            assert required is False