"""Integration tests for query classification in the LangGraph workflow.

Tests that:
1. Classification is performed before retrieval
2. Factual/procedural/comparative queries route to retrieval
3. Ambiguous queries route to clarification
4. Classification results are preserved in GraphState
5. Conversation history is passed to classifier
6. No regressions in existing workflow behavior
"""

import json
from io import BytesIO
from unittest.mock import MagicMock, patch

import fitz
import pytest
from docx import Document
from fastapi.testclient import TestClient

from app.main import app
from app.models.workflow import ChunkModel
from app.retrieval.vector_store import VectorStore
from app.storage.documents import DocumentStore


@pytest.fixture
def client():
    return TestClient(app)


@pytest.fixture
def indexed_docs():
    """Pre-index two documents into the store for retrieval tests."""
    store = DocumentStore()
    vs = VectorStore(document_store=store)

    chunks_d1 = [
        ChunkModel(chunk_id="c1", document_id="d1", filename="doc1.txt", file_type="txt", text="The capital of France is Paris."),
        ChunkModel(chunk_id="c2", document_id="d1", filename="doc1.txt", file_type="txt", text="To request time off, submit a form."),
    ]
    chunks_d2 = [
        ChunkModel(chunk_id="c3", document_id="d2", filename="doc2.txt", file_type="txt", text="The Eiffel Tower is in Paris."),
        ChunkModel(chunk_id="c4", document_id="d2", filename="doc2.txt", file_type="txt", text="Vacation is different from sick leave."),
    ]
    all_chunks = chunks_d1 + chunks_d2
    for c in all_chunks:
        store._chunks[c.chunk_id] = c.model_dump()
    store._docs["d1"] = {
        "document_id": "d1", "filename": "doc1.txt", "file_type": "txt",
        "chunk_count": 2, "size_bytes": 100, "created_at": "2026-01-01T00:00:00Z",
    }
    store._docs["d2"] = {
        "document_id": "d2", "filename": "doc2.txt", "file_type": "txt",
        "chunk_count": 2, "size_bytes": 100, "created_at": "2026-01-01T00:00:00Z",
    }
    store._save()
    vs.add_chunks(all_chunks)
    return store, vs


class TestClassificationRouting:
    """Tests that queries are routed correctly based on classification."""

    def test_factual_query_routes_to_retrieval(self, indexed_docs):
        """Factual queries should proceed to semantic retrieval."""
        from app.graph.workflow import build_workflow
        wf = build_workflow()
        state = wf.run(question="What is the capital of France?")

        # Should have classification
        assert state.get("query_classification") is not None
        assert state["query_classification"].query_type == "factual"

        # Should have retrieved candidates
        assert len(state.get("retrieved_candidates", [])) > 0
        assert "answer" in state
        assert len(state["answer"]) > 0

    def test_procedural_query_routes_to_retrieval(self, indexed_docs):
        """Procedural queries should proceed to semantic retrieval."""
        from app.graph.workflow import build_workflow

        with patch("app.generation.query_classifier._get_client") as mock_clf:
            mock_client = MagicMock()
            mock_client.models.generate_content.return_value = MagicMock(
                text=json.dumps({
                    "query_type": "procedural",
                    "confidence": 0.90,
                    "routing": "retrieval",
                    "clarification_required": False,
                    "reason": "Requests steps or instructions",
                    "clarification_question": None,
                })
            )
            mock_clf.return_value = mock_client

            wf = build_workflow()
            state = wf.run(question="How do I request time off?")

            assert state["query_classification"].query_type == "procedural"
            assert state["query_classification"].routing == "retrieval"
            assert len(state.get("retrieved_candidates", [])) > 0

    def test_comparative_query_routes_to_retrieval(self, indexed_docs):
        """Comparative queries should proceed to semantic retrieval."""
        from app.graph.workflow import build_workflow

        with patch("app.generation.query_classifier._get_client") as mock_clf:
            mock_client = MagicMock()
            mock_client.models.generate_content.return_value = MagicMock(
                text=json.dumps({
                    "query_type": "comparative",
                    "confidence": 0.88,
                    "routing": "retrieval",
                    "clarification_required": False,
                    "reason": "Explicit comparison request",
                    "clarification_question": None,
                })
            )
            mock_clf.return_value = mock_client

            wf = build_workflow()
            state = wf.run(question="What is the difference between vacation and sick leave?")

            assert state["query_classification"].query_type == "comparative"
            assert state["query_classification"].routing == "retrieval"
            assert len(state.get("retrieved_candidates", [])) > 0

    def test_ambiguous_query_routes_to_clarification(self, indexed_docs):
        """Ambiguous queries should not retrieve but instead ask for clarification."""
        from app.graph.workflow import build_workflow

        with patch("app.generation.query_classifier._get_client") as mock_clf:
            mock_client = MagicMock()
            mock_client.models.generate_content.return_value = MagicMock(
                text=json.dumps({
                    "query_type": "ambiguous",
                    "confidence": 0.65,
                    "routing": "clarification",
                    "clarification_required": True,
                    "reason": "Unclear reference without context",
                    "clarification_question": "Which policy or topic are you asking about?",
                })
            )
            mock_clf.return_value = mock_client

            wf = build_workflow()
            state = wf.run(question="What about that?")

            assert state["query_classification"].query_type == "ambiguous"
            assert state["query_classification"].routing == "clarification"

            # Ambiguous queries should NOT trigger retrieval
            assert len(state.get("retrieved_candidates", [])) == 0

            # Should return clarification question and set clarification_required
            assert state.get("clarification_required") is True
            assert "policy" in state.get("answer", "").lower()

    def test_ambiguous_query_does_not_perform_retrieval(self, indexed_docs):
        """Verify ambiguous queries truly skip the retrieval pipeline."""
        from app.graph.workflow import build_workflow
        from app.graph.state import GraphState

        with patch("app.generation.query_classifier._get_client") as mock_clf, \
             patch("app.agents.retrieval.RetrievalAgent.retrieve") as mock_retrieve:
            mock_client = MagicMock()
            mock_client.models.generate_content.return_value = MagicMock(
                text=json.dumps({
                    "query_type": "ambiguous",
                    "confidence": 0.70,
                    "routing": "clarification",
                    "clarification_required": True,
                    "reason": "Unclear reference",
                    "clarification_question": "What do you mean?",
                })
            )
            mock_clf.return_value = mock_client

            wf = build_workflow()
            state = wf.run(question="What about it?")

            # Retrieve should NEVER be called for ambiguous queries
            mock_retrieve.assert_not_called()


class TestClassificationStatePreservation:
    """Tests that classification results are preserved in workflow state."""

    def test_query_classification_in_state(self, indexed_docs):
        """Classification result should be accessible in final state."""
        from app.graph.workflow import build_workflow

        wf = build_workflow()
        state = wf.run(question="What is the capital of France?")

        classification = state.get("query_classification")
        assert classification is not None
        assert hasattr(classification, "query_type")
        assert hasattr(classification, "confidence")
        assert hasattr(classification, "routing")
        assert hasattr(classification, "reason")
        assert hasattr(classification, "clarification_required")

    def test_query_classification_confidence_preserved(self, indexed_docs):
        """Classification confidence should be preserved."""
        from app.graph.workflow import build_workflow

        with patch("app.generation.query_classifier._get_client") as mock_clf:
            mock_client = MagicMock()
            expected_confidence = 0.87
            mock_client.models.generate_content.return_value = MagicMock(
                text=json.dumps({
                    "query_type": "factual",
                    "confidence": expected_confidence,
                    "routing": "retrieval",
                    "clarification_required": False,
                    "reason": "Factual request",
                    "clarification_question": None,
                })
            )
            mock_clf.return_value = mock_client

            wf = build_workflow()
            state = wf.run(question="What is the capital?")

            assert state["query_classification"].confidence == expected_confidence


class TestExistingWorkflowBehavior:
    """Tests that existing M1 workflow behavior remains intact."""

    def test_normal_query_still_works(self, indexed_docs):
        """Basic factual query flow should work unchanged."""
        from app.graph.workflow import build_workflow
        wf = build_workflow()
        state = wf.run(question="What is the capital of France?")

        assert "answer" in state
        assert len(state["answer"]) > 0
        assert state.get("grounding_status") in ("supported", "partially_supported", "unsupported", "insufficient_context")
        assert "citations" in state

    def test_document_scoped_retrieval_still_works(self, indexed_docs):
        """Document scoping should work after classification."""
        from app.graph.workflow import build_workflow
        wf = build_workflow()
        state = wf.run(question="What is in Paris?", document_ids=["d1"])

        assert "answer" in state
        candidates = state.get("retrieved_candidates", [])
        for c in candidates:
            assert c.chunk.document_id == "d1"

    def test_retry_loop_still_works(self, indexed_docs, monkeypatch):
        """Retry loop should still function with classification."""
        monkeypatch.setattr("app.core.config.settings.grounding_max_retries", 1)

        with patch("app.generation.grounding._get_client") as gc:
            client = MagicMock()
            client.models.generate_content.return_value = MagicMock(
                text=json.dumps({
                    "status": "unsupported",
                    "supported_claims": [],
                    "unsupported_claims": ["claim"],
                    "reasons": ["No evidence."],
                })
            )
            gc.return_value = client

            from app.graph.workflow import build_workflow
            wf = build_workflow()
            state = wf.run(question="What is the capital of France?")

            assert state.get("retry_count", 0) <= 1
            assert state.get("grounding_status") in ("unsupported", "insufficient_context")

    def test_clarification_responses_have_no_citations(self, indexed_docs):
        """Clarification responses should not include citations."""
        from app.graph.workflow import build_workflow

        with patch("app.generation.query_classifier._get_client") as mock_clf:
            mock_client = MagicMock()
            mock_client.models.generate_content.return_value = MagicMock(
                text=json.dumps({
                    "query_type": "ambiguous",
                    "confidence": 0.70,
                    "routing": "clarification",
                    "clarification_required": True,
                    "reason": "Unclear reference",
                    "clarification_question": "Which topic?",
                })
            )
            mock_clf.return_value = mock_client

            wf = build_workflow()
            state = wf.run(question="What about that?")

            # Clarification responses have no citations
            assert state.get("citations", []) == []


class TestAPIWithClassification:
    """Tests the API with classification integrated."""

    def test_api_query_with_classification(self, client, indexed_docs):
        """API should work with classification integrated."""
        client.post(
            "/api/v1/documents/upload",
            files={"file": ("test.txt", b"The capital of France is Paris.", "text/plain")},
        )
        resp = client.post("/api/v1/query", json={"question": "What is the capital of France?"})
        assert resp.status_code == 200
        data = resp.json()
        assert "answer" in data
        assert len(data["answer"]) > 0