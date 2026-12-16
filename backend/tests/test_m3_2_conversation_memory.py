"""M3.2 Conversation Memory Agent Tests.

Tests relevant context selection, token budgeting, pronoun resolution,
and conversation persistence.
"""

import pytest
from app.agents.conversation_memory import ConversationMemoryAgent


class TestConversationStorage:
    """Test basic storage and retrieval."""

    def test_save_and_load_simple(self):
        """Save and load basic exchange."""
        agent = ConversationMemoryAgent()
        conv_id = "test-conv-001"

        agent.save_exchange(conv_id, "What is annual leave?", "20 days per year")
        history = agent.load(conv_id)

        assert len(history) == 2
        assert history[0]["role"] == "user"
        assert history[0]["content"] == "What is annual leave?"
        assert history[1]["role"] == "assistant"
        assert history[1]["content"] == "20 days per year"

    def test_save_with_metadata(self):
        """Save exchange with metadata."""
        agent = ConversationMemoryAgent()
        conv_id = "test-conv-002"

        metadata = {
            "document_ids": ["doc-001"],
            "grounding_status": "supported",
            "confidence": "HIGH",
            "query_type": "factual"
        }

        agent.save_exchange(conv_id, "What is the policy?", "The policy states...", metadata)
        history = agent.load(conv_id, include_metadata=True)

        assert len(history) == 2
        assert history[1]["metadata"]["grounding_status"] == "supported"
        assert history[1]["metadata"]["document_ids"] == ["doc-001"]

    def test_entity_extraction(self):
        """Entities are extracted and stored."""
        agent = ConversationMemoryAgent()
        conv_id = "test-conv-003"

        agent.save_exchange(
            conv_id,
            "What is parental leave policy?",
            "Parental leave provides 16 weeks for primary caregivers."
        )

        history = agent.load(conv_id, include_metadata=True)

        # Check that entities were extracted
        assert history[0]["metadata"] is not None
        assert "entities" in history[0]["metadata"]
        entities = history[0]["metadata"]["entities"]
        assert any("parental" in e for e in entities)


class TestRelevantContextSelection:
    """Test semantic relevance and token budgeting."""

    def test_relevant_context_with_entity_overlap(self):
        """Select messages with entity overlap."""
        agent = ConversationMemoryAgent()
        conv_id = "test-conv-rel-001"

        # Create conversation history
        agent.save_exchange(conv_id, "What is annual leave?", "20 days per year")
        agent.save_exchange(conv_id, "What is parental leave?", "16 weeks for primary caregiver")
        agent.save_exchange(conv_id, "What about sick leave?", "10 days per year")

        # Query about annual leave should retrieve relevant context
        history = agent.load_relevant(conv_id, "Tell me more about annual leave entitlement")

        # Should have selected relevant exchanges
        assert len(history) >= 2  # At least one exchange

        # The annual leave exchange should be included
        content = " ".join(msg["content"] for msg in history)
        assert "annual leave" in content.lower()

    def test_pronoun_reference_boosts_recent(self):
        """Pronoun references boost recent messages."""
        agent = ConversationMemoryAgent()
        conv_id = "test-conv-rel-002"

        # Create conversation history
        agent.save_exchange(conv_id, "What is annual leave?", "20 days per year")
        agent.save_exchange(conv_id, "What is parental leave?", "16 weeks for primary caregiver")
        agent.save_exchange(conv_id, "What about sick leave?", "10 days per year")

        # Query with pronoun should include recent context
        history = agent.load_relevant(conv_id, "How do I apply for it?")

        # Should include recent messages due to pronoun reference
        assert len(history) >= 2

        # Most recent exchange should be present
        content = " ".join(msg["content"] for msg in history)
        assert "sick leave" in content.lower() or "parental leave" in content.lower()

    def test_token_budget_enforcement(self):
        """Token budget limits context size."""
        agent = ConversationMemoryAgent()
        conv_id = "test-conv-rel-003"

        # Create many exchanges
        for i in range(10):
            agent.save_exchange(
                conv_id,
                f"Question {i} about leave policy number {i}",
                f"Answer {i} explains the policy in detail for case {i}" * 10  # Long answer
            )

        # Request with small token budget
        history = agent.load_relevant(conv_id, "Tell me about policy", max_tokens=200)

        # Should have limited the results
        assert len(history) > 0

        # Estimate total tokens
        total_text = " ".join(msg["content"] for msg in history)
        estimated_tokens = len(total_text) // 4

        # Should be roughly within budget (allow some margin)
        assert estimated_tokens <= 300  # 200 + 50% margin

    def test_exchange_respects_token_budget(self, tmp_path):
        """An exchange must fit the budget without deleting stored history."""
        from app.agents.conversation_memory import ConversationMemoryAgent

        agent = ConversationMemoryAgent(tmp_path / "budget_test.db")
        question = "What is the annual leave policy?"
        answer = "Employees receive annual leave. " * 20

        agent.save_exchange("budget-test", question, answer)

        # An oversized exchange must not bypass the budget.
        history = agent.load_relevant(
            "budget-test", question, max_tokens=1
        )
        assert history == []

        # With sufficient budget, return the complete exchange.
        history = agent.load_relevant(
            "budget-test", question, max_tokens=2000
        )
        assert [(m["role"], m["content"]) for m in history] == [
            ("user", question),
            ("assistant", answer),
        ]

        # Context exclusion must not delete persisted messages.
        assert len(agent.load("budget-test")) == 2


class TestFollowUpQueries:
    """Test follow-up and pronoun resolution scenarios."""

    def test_follow_up_with_it(self):
        """Follow-up with 'it' pronoun."""
        agent = ConversationMemoryAgent()
        conv_id = "test-conv-follow-001"

        # First exchange
        agent.save_exchange(conv_id, "What is parental leave?", "16 weeks for primary caregivers")

        # Follow-up with pronoun
        history = agent.load_relevant(conv_id, "How long is it available?")

        # Should include the previous context
        assert len(history) >= 2
        content = " ".join(msg["content"] for msg in history)
        assert "parental leave" in content.lower()

    def test_follow_up_with_that(self):
        """Follow-up with 'that' reference."""
        agent = ConversationMemoryAgent()
        conv_id = "test-conv-follow-002"

        agent.save_exchange(conv_id, "What is annual leave?", "20 days per year")

        history = agent.load_relevant(conv_id, "How do I apply for that?")

        assert len(history) >= 2
        content = " ".join(msg["content"] for msg in history)
        assert "annual leave" in content.lower()

    def test_follow_up_with_previous(self):
        """Follow-up referencing 'previous' policy."""
        agent = ConversationMemoryAgent()
        conv_id = "test-conv-follow-003"

        agent.save_exchange(conv_id, "Tell me about sick leave", "10 days per year")
        agent.save_exchange(conv_id, "What about annual leave?", "20 days per year")

        history = agent.load_relevant(conv_id, "Compare it to the previous policy")

        # Should include multiple exchanges for comparison
        assert len(history) >= 2
        content = " ".join(msg["content"] for msg in history)
        # Should have context about both policies
        assert "leave" in content.lower()


class TestTopicContinuation:
    """Test topic tracking and continuation."""

    def test_topic_continuation(self):
        """Continuing same topic retrieves relevant history."""
        agent = ConversationMemoryAgent()
        conv_id = "test-conv-topic-001"

        # Build up conversation about leave policies
        agent.save_exchange(conv_id, "What is annual leave?", "20 days per year")
        agent.save_exchange(conv_id, "When can I take it?", "After probation period")
        agent.save_exchange(conv_id, "Can it roll over?", "No, must be used in calendar year")

        # New question on same topic
        history = agent.load_relevant(conv_id, "What if I don't use all my annual leave?")

        # Should include relevant topic context
        assert len(history) >= 2
        content = " ".join(msg["content"] for msg in history)
        assert "annual" in content.lower() or "leave" in content.lower()

    def test_topic_switching(self):
        """New topic doesn't force old irrelevant context."""
        agent = ConversationMemoryAgent()
        conv_id = "test-conv-topic-002"

        # Conversation about leave
        agent.save_exchange(conv_id, "What is annual leave?", "20 days per year")
        agent.save_exchange(conv_id, "Can I roll it over?", "No")

        # Switch to completely different topic
        agent.save_exchange(conv_id, "What is the VPN setup?", "Use company VPN client")
        agent.save_exchange(conv_id, "Where do I download it?", "From IT portal")

        # Query about VPN should primarily get VPN context
        history = agent.load_relevant(conv_id, "How do I configure VPN on Mac?")

        # Should have VPN-related content
        content = " ".join(msg["content"] for msg in history)
        assert "vpn" in content.lower() or "download" in content.lower()


class TestConversationIsolation:
    """Test conversation isolation and persistence."""

    def test_conversation_isolation(self):
        """Different conversations are isolated."""
        agent = ConversationMemoryAgent()

        conv1 = "test-conv-iso-001"
        conv2 = "test-conv-iso-002"

        agent.save_exchange(conv1, "Question 1", "Answer 1")
        agent.save_exchange(conv2, "Question 2", "Answer 2")

        history1 = agent.load(conv1)
        history2 = agent.load(conv2)

        # Should be separate
        assert len(history1) == 2
        assert len(history2) == 2
        assert history1[0]["content"] == "Question 1"
        assert history2[0]["content"] == "Question 2"

    def test_persistence_across_restarts(self):
        """Conversation persists across agent restarts."""
        conv_id = "test-conv-persist-001"

        # First agent instance
        agent1 = ConversationMemoryAgent()
        agent1.save_exchange(conv_id, "What is the policy?", "The policy is...")

        # New agent instance (simulates restart)
        agent2 = ConversationMemoryAgent()
        history = agent2.load(conv_id)

        # Should have persisted data
        assert len(history) == 2
        assert history[0]["content"] == "What is the policy?"


class TestDocumentReferences:
    """Test document reference tracking."""

    def test_get_referenced_documents(self):
        """Extract referenced document IDs."""
        agent = ConversationMemoryAgent()
        conv_id = "test-conv-docs-001"

        # Save exchanges with document references
        agent.save_exchange(
            conv_id,
            "What does the handbook say?",
            "The handbook explains...",
            {"document_ids": ["doc-001", "doc-002"]}
        )
        agent.save_exchange(
            conv_id,
            "What about the policy?",
            "The policy states...",
            {"document_ids": ["doc-003"]}
        )

        docs = agent.get_referenced_documents(conv_id)

        # Should have all referenced documents
        assert set(docs) == {"doc-001", "doc-002", "doc-003"}


class TestEdgeCases:
    """Test edge cases and error handling."""

    def test_empty_conversation(self):
        """Empty conversation returns empty list."""
        agent = ConversationMemoryAgent()
        history = agent.load("non-existent-conv")
        assert history == []

    def test_relevant_load_empty_conversation(self):
        """Relevant load on empty conversation returns empty list."""
        agent = ConversationMemoryAgent()
        history = agent.load_relevant("non-existent-conv", "some query")
        assert history == []

    def test_clear_conversation(self):
        """Clear removes all messages."""
        agent = ConversationMemoryAgent()
        conv_id = "test-conv-clear-001"

        agent.save_exchange(conv_id, "Question", "Answer")
        agent.clear(conv_id)

        history = agent.load(conv_id)
        assert history == []

    def test_get_last_user_query(self):
        """Get most recent user query."""
        agent = ConversationMemoryAgent()
        conv_id = "test-conv-last-001"

        agent.save_exchange(conv_id, "First question", "First answer")
        agent.save_exchange(conv_id, "Second question", "Second answer")

        last_query = agent.get_last_user_query(conv_id)
        assert last_query == "Second question"

    def test_get_last_user_query_empty(self):
        """Get last query from empty conversation returns None."""
        agent = ConversationMemoryAgent()
        last_query = agent.get_last_user_query("non-existent-conv")
        assert last_query is None