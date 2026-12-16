"""Regression: a low-evidence response must not discard available retrieval evidence."""
from types import SimpleNamespace
from unittest.mock import Mock

from app.api.routes import query as query_module
from app.models.requests import QueryRequest
from app.models.responses import TransparencyPanel


def _state(**extra):
    state = {
        "context": None,
        "answer": "No sufficiently supported answer.",
        "citations": [],
        "confidence": "LOW",
        "grounding_status": "insufficient_context",
        "retrieved_candidates": [object()],
        "reranked_chunks": [],
        "conversation_id": None,
    }
    state.update(extra)
    return state


def test_requested_transparency_retains_retrieval_without_context(monkeypatch):
    state = _state()
    monkeypatch.setattr(query_module, "build_workflow", lambda: SimpleNamespace(run=lambda **kwargs: state))
    panel = TransparencyPanel(retrieved_chunks=[], reranked_chunks=[], selected_chunks=[], cited_chunks=[])
    builder = Mock(return_value=panel)
    monkeypatch.setattr(query_module, "build_transparency_panel", builder)
    response = query_module.query(QueryRequest(question="What is missing?", include_transparency=True))
    assert response.transparency is not None
    assert response.retrieval_metadata.candidate_count == 1
    builder.assert_called_once()
    assert builder.call_args.kwargs["retrieved_candidates"] == state["retrieved_candidates"]
    assert builder.call_args.kwargs["selected_chunks"] == []


def test_pending_clarification_does_not_manufacture_evidence(monkeypatch):
    state = _state(clarification_required=True, grounding_status="clarification_required", retrieved_candidates=[])
    monkeypatch.setattr(query_module, "build_workflow", lambda: SimpleNamespace(run=lambda **kwargs: state))
    builder = Mock()
    monkeypatch.setattr(query_module, "build_transparency_panel", builder)
    response = query_module.query(QueryRequest(question="What is it?", include_transparency=True))
    assert response.clarification_required
    assert response.transparency is None
    builder.assert_not_called()