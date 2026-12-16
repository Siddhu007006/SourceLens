"""Regression tests for transparency builder fix.

Tests that:
1. _extract_stage_timing handles WorkflowEvent objects with attribute access
2. _extract_stage_timing handles dict objects with .get() access
3. Stage timing is correctly extracted from both formats
"""
import pytest
from app.generation.transparency_builder import _extract_stage_timing
from app.models.workflow import WorkflowEvent


def test_extract_stage_timing_with_workflow_event():
    """Test that _extract_stage_timing handles WorkflowEvent objects."""
    events = [
        WorkflowEvent(
            stage="retrieve_candidates",
            message="Retrieval completed",
            latency_ms=15.5,
            data={"candidate_count": 5}
        ),
        WorkflowEvent(
            stage="rerank_candidates",
            message="Reranking completed",
            latency_ms=2.3,
            data={"reranked_count": 3}
        ),
        WorkflowEvent(
            stage="check_evidence_sufficiency",
            message="Evidence sufficiency checked",
            latency_ms=3100.0,
            data={"sufficiency": "sufficient"}
        ),
    ]

    timing = _extract_stage_timing(events)

    assert timing["retrieve_candidates"] == 15.5
    assert timing["rerank_candidates"] == 2.3
    assert timing["check_evidence_sufficiency"] == 3100.0
    assert len(timing) == 3


def test_extract_stage_timing_with_dict():
    """Test that _extract_stage_timing handles dict objects."""
    events = [
        {
            "stage": "retrieve_candidates",
            "message": "Retrieval completed",
            "latency_ms": 15.5,
            "data": {"candidate_count": 5}
        },
        {
            "stage": "rerank_candidates",
            "message": "Reranking completed",
            "latency_ms": 2.3,
            "data": {"reranked_count": 3}
        },
    ]

    timing = _extract_stage_timing(events)

    assert timing["retrieve_candidates"] == 15.5
    assert timing["rerank_candidates"] == 2.3
    assert len(timing) == 2


def test_extract_stage_timing_mixed():
    """Test that _extract_stage_timing handles mixed WorkflowEvent and dict objects."""
    events = [
        WorkflowEvent(
            stage="retrieve_candidates",
            message="Retrieval completed",
            latency_ms=15.5,
            data={}
        ),
        {
            "stage": "rerank_candidates",
            "message": "Reranking completed",
            "latency_ms": 2.3,
            "data": {}
        },
    ]

    timing = _extract_stage_timing(events)

    assert timing["retrieve_candidates"] == 15.5
    assert timing["rerank_candidates"] == 2.3
    assert len(timing) == 2


def test_extract_stage_timing_with_none_latency():
    """Test that _extract_stage_timing skips events with None latency."""
    events = [
        WorkflowEvent(
            stage="retrieve_candidates",
            message="Retrieval completed",
            latency_ms=15.5,
            data={}
        ),
        WorkflowEvent(
            stage="some_stage",
            message="Some stage",
            latency_ms=None,
            data={}
        ),
    ]

    timing = _extract_stage_timing(events)

    assert timing["retrieve_candidates"] == 15.5
    assert "some_stage" not in timing
    assert len(timing) == 1


def test_extract_stage_timing_empty():
    """Test that _extract_stage_timing returns empty dict for empty events."""
    timing = _extract_stage_timing([])
    assert timing == {}


def test_extract_stage_timing_with_none_events():
    """Test that _extract_stage_timing returns empty dict for None events."""
    timing = _extract_stage_timing(None)
    assert timing == {}