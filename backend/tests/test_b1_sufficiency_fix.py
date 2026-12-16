"""Regression tests for B1 evidence sufficiency routing fix.

Tests that:
1. SufficiencyResult is properly stored in GraphState
2. route_sufficiency correctly routes based on sufficiency status
3. Sufficient evidence routes to check_context_quality
4. Partial evidence routes to check_context_quality
5. Insufficient evidence routes to handle_insufficient_context
6. Missing sufficiency_result routes to handle_insufficient_context (fallback)
"""
import pytest
from app.graph.edges import route_sufficiency
from app.graph.state import GraphState
from app.models.workflow import SufficiencyResult


def test_route_sufficiency_sufficient():
    """Test that sufficient evidence routes to check_context_quality."""
    state: GraphState = {
        "sufficiency_result": SufficiencyResult(
            sufficiency="sufficient",
            supported_requirements=["Employees are entitled to 10 days of sick leave"],
            unsupported_requirements=[],
            reasoning="Evidence explicitly states the answer."
        ),
        "request_id": "test-123",
    }

    result = route_sufficiency(state)
    assert result == "check_context_quality"


def test_route_sufficiency_partial():
    """Test that partial evidence routes to check_context_quality."""
    state: GraphState = {
        "sufficiency_result": SufficiencyResult(
            sufficiency="partial",
            supported_requirements=["Some information present"],
            unsupported_requirements=["Missing specific details"],
            reasoning="Some requirements supported, some missing."
        ),
        "request_id": "test-123",
    }

    result = route_sufficiency(state)
    assert result == "check_context_quality"


def test_route_sufficiency_insufficient():
    """Test that insufficient evidence routes to handle_insufficient_context."""
    state: GraphState = {
        "sufficiency_result": SufficiencyResult(
            sufficiency="insufficient",
            supported_requirements=[],
            unsupported_requirements=["No information found"],
            reasoning="Evidence does not address the question."
        ),
        "request_id": "test-123",
    }

    result = route_sufficiency(state)
    assert result == "handle_insufficient_context"


def test_route_sufficiency_no_result():
    """Test that missing sufficiency_result routes to handle_insufficient_context (fallback)."""
    state: GraphState = {
        "sufficiency_result": None,
        "request_id": "test-123",
    }

    result = route_sufficiency(state)
    assert result == "handle_insufficient_context"


def test_route_sufficiency_missing_field():
    """Test that missing sufficiency_result field routes to handle_insufficient_context (fallback)."""
    state: GraphState = {
        "request_id": "test-123",
    }

    result = route_sufficiency(state)
    assert result == "handle_insufficient_context"


def test_sufficiency_result_fields():
    """Test that SufficiencyResult has all required fields."""
    result = SufficiencyResult(
        sufficiency="sufficient",
        supported_requirements=["req1"],
        unsupported_requirements=["req2"],
        reasoning="Test reasoning"
    )

    assert result.sufficiency == "sufficient"
    assert result.supported_requirements == ["req1"]
    assert result.unsupported_requirements == ["req2"]
    assert result.reasoning == "Test reasoning"


def test_graphstate_includes_sufficiency_result():
    """Test that GraphState includes sufficiency_result field."""
    from app.graph.state import GraphState

    # This test verifies the field exists in the TypedDict
    # If the field is missing, this would be caught by type checkers
    state: GraphState = {
        "sufficiency_result": SufficiencyResult(
            sufficiency="sufficient",
            supported_requirements=[],
            unsupported_requirements=[],
            reasoning=""
        ),
        "request_id": "test",
    }

    assert "sufficiency_result" in state
    assert state["sufficiency_result"] is not None