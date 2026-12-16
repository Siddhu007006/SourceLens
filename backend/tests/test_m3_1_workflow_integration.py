"""M3.1 Workflow Integration Tests.

Tests the complete clarification workflow through the actual LangGraph workflow,
verifying all M3.1 requirements including:
- Multi-turn clarification
- Refined query reclassification
- Original query and document scope preservation
- Partial resolution handling
- State persistence across turns
"""

import json
from unittest.mock import MagicMock
import pytest

from app.graph.workflow import QueryWorkflow
from app.storage.clarification_state import ClarificationStateStore, ClarificationStatus, ClarificationRequirement


class TestM3_1WorkflowIntegration:
    """Integration tests for M3.1 clarification workflow."""

    def test_clear_query_no_clarification(self):
        """Clear factual query should not trigger clarification."""
        wf = QueryWorkflow()

        state = wf.run(question="What is the annual leave entitlement?")

        # Should not require clarification
        assert state.get("clarification_required") == False
        assert state.get("pending_clarification_state") is None

        # Should have classification
        assert state.get("query_classification") is not None
        assert state["query_classification"].query_type == "factual"

    def test_ambiguous_query_triggers_clarification(self, monkeypatch):
        """Ambiguous query should create clarification state and return question."""
        from app.generation import query_classifier
        from app.agents import multi_part_analyzer

        # Mock classifier to return ambiguous
        classify_client = query_classifier._get_client()
        classify_client.models.generate_content.return_value = MagicMock(
            text=json.dumps({
                "query_type": "ambiguous",
                "confidence": 0.4,
                "routing": "clarification",
                "clarification_required": True,
                "reason": "Query contains unresolved reference",
                "clarification_question": "Which policy are you asking about?",
            })
        )

        # Mock multi-part analyzer
        multi_part_client = multi_part_analyzer._get_client()
        multi_part_client.models.generate_content.return_value = MagicMock(
            text=json.dumps({
                "is_multi_part": True,
                "total_requirements": 2,
                "total_resolved": 1,
                "total_unresolved": 1,
                "requirements": [
                    {"aspect": 'Policy type', "question": 'Which policy type?', "is_clear": False, "depends_on": None, "analysis": 'Missing information'},
                    {"aspect": 'Information requested', "question": None, "is_clear": True, "depends_on": None, "analysis": 'Clear'}
                ]
            })
        )

        wf = QueryWorkflow()
        conversation_id = "test-conv-001"

        state = wf.run(
            question="What is the policy?",
            conversation_id=conversation_id
        )

        # Should require clarification
        assert state.get("clarification_required") == True
        assert state.get("clarification_question") is not None
        assert "policy" in state["clarification_question"].lower()

        # Should have created clarification state
        store = ClarificationStateStore()
        pending = store.load(conversation_id)
        assert pending is not None
        assert pending.status == ClarificationStatus.PENDING
        assert pending.original_query == "What is the policy?"

    def test_single_turn_clarification_resolution(self, monkeypatch):
        """Single clarification response should refine and reclassify query."""
        from app.generation import query_classifier
        from app.agents import multi_part_analyzer
        from app.storage.clarification_state import ClarificationState

        conversation_id = "test-conv-002"

        # Setup: Create pending clarification state
        store = ClarificationStateStore()
        store.create(ClarificationState(
            conversation_id=conversation_id,
            original_query="What is the policy?",
            refined_query="",
            document_ids=[],
            requirements=[
                ClarificationRequirement(aspect='Policy type', question='Which policy type?' or "", resolved=False)
            ],
            clarification_question="Which policy are you asking about?",
            clarification_responses=[],
            turn_count=0,
            status=ClarificationStatus.PENDING
        ))

        # Mock multi-part analyzer for refined query
        multi_part_client = multi_part_analyzer._get_client()
        multi_part_client.models.generate_content.return_value = MagicMock(
            text=json.dumps({
                "is_multi_part": False,
                "total_requirements": 1,
                "total_resolved": 1,
                "total_unresolved": 0,
                "requirements": [
                    {"aspect": 'Annual leave policy', "question": None, "is_clear": True, "depends_on": None, "analysis": 'Clear'}
                ]
            })
        )

        # Mock classifier to return factual for refined query
        classify_client = query_classifier._get_client()
        def classify_refined(model, contents, config=None):
            # Check if it's the refined query
            content_str = str(contents)
            if "annual leave" in content_str.lower():
                return MagicMock(text=json.dumps({
                    "query_type": "factual",
                    "confidence": 0.9,
                    "routing": "retrieval",
                    "clarification_required": False,
                    "reason": "Clear factual query about annual leave",
                    "clarification_question": None,
                }))
            return MagicMock(text=json.dumps({
                "query_type": "ambiguous",
                "confidence": 0.5,
                "routing": "clarification",
                "clarification_required": True,
                "reason": "Query unclear",
                "clarification_question": "Please clarify",
            }))

        classify_client.models.generate_content.side_effect = classify_refined

        wf = QueryWorkflow()

        # User provides clarification response
        state = wf.run(
            question="annual leave policy",
            conversation_id=conversation_id
        )

        # Should process clarification and resolve
        assert state.get("clarification_required") == False
        assert state.get("refined_query") is not None
        assert "annual leave" in state["refined_query"].lower()

        # Refined query should have been reclassified
        assert state.get("query_classification") is not None
        assert state["query_classification"].query_type == "factual"

        # State should be resolved
        final_state = store.load(conversation_id)
        assert final_state is None or final_state.status == ClarificationStatus.RESOLVED

    def test_multi_turn_clarification(self, monkeypatch):
        """Multiple clarification turns should accumulate responses."""
        from app.generation import query_classifier
        from app.agents import multi_part_analyzer
        from app.storage.clarification_state import ClarificationState

        conversation_id = "test-conv-003"

        # Setup: Create pending clarification state
        store = ClarificationStateStore()
        store.create(ClarificationState(
            conversation_id=conversation_id,
            original_query="Compare the policies",
            refined_query="",
            document_ids=[],
            requirements=[
                ClarificationRequirement(aspect='First policy', question='Which first policy?' or "", resolved=False),
                ClarificationRequirement(aspect='Second policy', question='Which second policy?' or "", resolved=False)
            ],
            clarification_question="Which two policies would you like to compare?",
            clarification_responses=[],
            turn_count=0,
            status=ClarificationStatus.PENDING
        ))

        # Turn 1: Partial clarification
        multi_part_client = multi_part_analyzer._get_client()
        multi_part_client.models.generate_content.return_value = MagicMock(
            text=json.dumps({
                "is_multi_part": True,
                "total_requirements": 2,
                "total_resolved": 1,
                "total_unresolved": 1,
                "requirements": [
                    {"aspect": 'Annual leave policy', "question": None, "is_clear": True, "depends_on": None, "analysis": 'Clear'},
                    {"aspect": 'Second policy', "question": 'Which second policy?', "is_clear": False, "depends_on": None, "analysis": 'Missing information'}
                ]
            })
        )

        wf = QueryWorkflow()

        state1 = wf.run(
            question="annual leave policy",
            conversation_id=conversation_id
        )

        # Should still require clarification
        assert state1.get("clarification_required") == True
        assert state1.get("clarification_question") is not None

        # Should have stored first response
        pending = store.load(conversation_id)
        assert pending is not None
        assert len(pending.clarification_responses) == 1
        assert pending.clarification_responses[0] == "annual leave policy"

        # Turn 2: Complete clarification
        multi_part_client.models.generate_content.return_value = MagicMock(
            text=json.dumps({
                "is_multi_part": True,
                "total_requirements": 2,
                "total_resolved": 2,
                "total_unresolved": 0,
                "requirements": [
                    {"aspect": 'Annual leave policy', "question": None, "is_clear": True, "depends_on": None, "analysis": 'Clear'},
                    {"aspect": 'Parental leave policy', "question": None, "is_clear": True, "depends_on": None, "analysis": 'Clear'}
                ]
            })
        )

        # Mock classifier for complete refined query
        classify_client = query_classifier._get_client()
        classify_client.models.generate_content.return_value = MagicMock(
            text=json.dumps({
                "query_type": "comparative",
                "confidence": 0.95,
                "routing": "retrieval",
                "clarification_required": False,
                "reason": "Clear comparative query",
                "clarification_question": None,
            })
        )

        state2 = wf.run(
            question="parental leave policy",
            conversation_id=conversation_id
        )

        # Should be resolved
        assert state2.get("clarification_required") == False
        assert state2.get("refined_query") is not None

        # Both responses should be in refined query
        refined = state2["refined_query"]
        assert "annual leave" in refined.lower()
        assert "parental leave" in refined.lower()

        # Should be reclassified as comparative
        assert state2.get("query_classification") is not None
        assert state2["query_classification"].query_type == "comparative"

    def test_document_scope_preservation(self, monkeypatch):
        """Document IDs should be preserved throughout clarification."""
        from app.generation import query_classifier
        from app.agents import multi_part_analyzer

        # Mock ambiguous classification
        classify_client = query_classifier._get_client()
        classify_client.models.generate_content.return_value = MagicMock(
            text=json.dumps({
                "query_type": "ambiguous",
                "confidence": 0.4,
                "routing": "clarification",
                "clarification_required": True,
                "reason": "Unclear reference",
                "clarification_question": "Which document?",
            })
        )

        multi_part_client = multi_part_analyzer._get_client()
        multi_part_client.models.generate_content.return_value = MagicMock(
            text=json.dumps({
                "is_multi_part": False,
                "total_requirements": 1,
                "total_resolved": 0,
                "total_unresolved": 1,
                "requirements": [
                    {"aspect": 'Document reference', "question": 'Which document reference?', "is_clear": False, "depends_on": None, "analysis": 'Missing information'}
                ]
            })
        )

        wf = QueryWorkflow()
        conversation_id = "test-conv-004"
        document_ids = ["doc-001", "doc-002"]

        state = wf.run(
            question="What does it say?",
            document_ids=document_ids,
            conversation_id=conversation_id
        )

        # Document IDs should be preserved
        assert state.get("document_ids") == document_ids

        # Clarification state should include document IDs
        store = ClarificationStateStore()
        pending = store.load(conversation_id)
        assert pending is not None
        assert pending.document_ids == document_ids


class TestM3_1EdgeCases:
    """Edge case tests for M3.1 workflow."""

    def test_expired_state_handling(self):
        """Expired clarification states should be treated as new queries."""
        from app.storage.clarification_state import ClarificationState
        import sqlite3
        from datetime import datetime, timedelta, timezone

        conversation_id = "test-conv-expired"

        # Create an old state (simulate 25 hours ago by manipulating timestamp)
        store = ClarificationStateStore()
        old_state = ClarificationState(
            conversation_id=conversation_id,
            original_query="Old query",
            refined_query="",
            document_ids=[],
            requirements=[],
            clarification_question="Old question?",
            clarification_responses=[],
            turn_count=0,
            status=ClarificationStatus.PENDING
        )

        # Directly manipulate to make it old (this is a test-only approach)
        store.create(old_state)

        # Expire stale states (24h threshold)
        old_timestamp = (datetime.now(timezone.utc) - timedelta(hours=25)).isoformat()
        with sqlite3.connect(store.database_path) as conn:
            conn.execute("UPDATE clarification_states SET created_at = ?, updated_at = ? WHERE conversation_id = ?",
                         (old_timestamp, old_timestamp, conversation_id))
        expired = store.expire_stale(max_age_hours=24)

        # Should have expired the old state
        assert expired > 0

        # Loading should return None
        loaded = store.load(conversation_id)
        assert loaded is None or loaded.status == ClarificationStatus.EXPIRED

    def test_conversation_isolation(self):
        """Different conversations should have isolated clarification states."""
        from app.storage.clarification_state import ClarificationState

        store = ClarificationStateStore()

        # Create states for two different conversations
        conv1 = "test-conv-iso-001"
        conv2 = "test-conv-iso-002"

        store.create(ClarificationState(
            conversation_id=conv1,
            original_query="Query 1",
            refined_query="",
            document_ids=[],
            requirements=[],
            clarification_question="Question 1?",
            clarification_responses=[],
            turn_count=0,
            status=ClarificationStatus.PENDING
        ))

        store.create(ClarificationState(
            conversation_id=conv2,
            original_query="Query 2",
            refined_query="",
            document_ids=[],
            requirements=[],
            clarification_question="Question 2?",
            clarification_responses=[],
            turn_count=0,
            status=ClarificationStatus.PENDING
        ))

        # Load each state
        state1 = store.load(conv1)
        state2 = store.load(conv2)

        # Should be independent
        assert state1 is not None
        assert state2 is not None
        assert state1.original_query == "Query 1"
        assert state2.original_query == "Query 2"
        assert state1.clarification_question == "Question 1?"
        assert state2.clarification_question == "Question 2?"


def test_analyzer_only_ambiguity_routes_before_retrieval():
    from app.generation import query_classifier
    from app.agents import multi_part_analyzer
    query_classifier._get_client().models.generate_content.return_value = MagicMock(text=json.dumps({
        "query_type": "factual", "confidence": 0.9, "routing": "retrieval",
        "clarification_required": False, "reason": "Factual", "clarification_question": None,
    }))
    multi_part_analyzer._get_client().models.generate_content.return_value = MagicMock(text=json.dumps({
        "is_multi_part": True, "total_requirements": 2, "requirements": [
            {"aspect": "leave entitlement", "question": None, "is_clear": True, "depends_on": None, "analysis": "Clear"},
            {"aspect": "comparison policy", "question": "Which other policy?", "is_clear": False, "depends_on": None, "analysis": "Missing"},
        ],
    }))
    state = QueryWorkflow().run(question="What is annual leave and how does it compare to the other policy?")
    assert state["clarification_required"] is True
    assert state["clarification_question"] == "Which other policy?"
    assert not state.get("retrieved_candidates")
    assert not state.get("citations")
    assert ClarificationStateStore().load(state["conversation_id"]).status == ClarificationStatus.PENDING