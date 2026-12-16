"""Provider mocking utilities for M2.4 E2E tests.

This module provides reusable, deterministic mock response builders for external
AI provider calls (Gemini API). These mocks preserve actual LangGraph orchestration
while providing controlled, testable provider responses.

Design principles:
1. Mock external providers only - never mock workflow nodes or LangGraph execution
2. Return properly structured responses matching Gemini API format
3. Support all query types and grounding statuses
4. Enable deterministic E2E testing without real API calls
5. Handle module-level client singleton lifecycle correctly

Usage:
    from tests.mock_providers import (
        mock_classification,
        mock_generation,
        mock_grounding,
        mock_query_rewriter,
        mock_comparative_coverage,
    )

    @mock_classification(query_type="factual", confidence=0.95)
    @mock_generation(answer="The answer is 42 [S1].")
    @mock_grounding(status="supported")
    def test_factual_query(hr_indexed_docs):
        wf = build_workflow()
        state = wf.run(question="What is the answer?")
        assert "42" in state["answer"]
"""

import json
from functools import wraps
from typing import Any, Dict, List, Optional
from unittest.mock import MagicMock, patch


# ============================================================================
# Classification Mocking
# ============================================================================

def mock_classification(
    query_type: str = "factual",
    confidence: float = 0.95,
    routing: Optional[str] = None,
    clarification_required: bool = False,
    reason: Optional[str] = None,
    clarification_question: Optional[str] = None,
):
    """Mock query classification responses.

    Args:
        query_type: One of "factual", "procedural", "comparative", "ambiguous"
        confidence: Classification confidence (0.0-1.0)
        routing: "retrieval" or "clarification" (auto-determined if None)
        clarification_required: Whether clarification is needed (auto-set for ambiguous)
        reason: Explanation for classification
        clarification_question: Question text for ambiguous queries

    Returns:
        Decorator that patches app.generation.query_classifier._get_client

    Example:
        @mock_classification(query_type="factual", confidence=0.95)
        def test_factual(hr_indexed_docs):
            state = build_workflow().run(question="What is X?")
            assert state["query_classification"]["query_type"] == "factual"
    """
    # Auto-determine routing if not specified
    if routing is None:
        routing = "clarification" if query_type == "ambiguous" else "retrieval"

    # Auto-set clarification_required for ambiguous queries
    if query_type == "ambiguous":
        clarification_required = True
        if clarification_question is None:
            clarification_question = "Could you please clarify what you are referring to?"

    # Default reason
    if reason is None:
        reason_map = {
            "factual": "Direct factual information request",
            "procedural": "Query requests steps or instructions",
            "comparative": "Query compares multiple items",
            "ambiguous": "Query lacks sufficient context",
        }
        reason = reason_map.get(query_type, "Classification based on query structure")

    response_dict = {
        "query_type": query_type,
        "confidence": confidence,
        "routing": routing,
        "clarification_required": clarification_required,
        "reason": reason,
        "clarification_question": clarification_question,
    }

    def decorator(func):
        @wraps(func)
        @patch("app.generation.query_classifier._get_client")
        def wrapper(mock_client, *args, **kwargs):
            # Configure mock to return JSON response
            mock_instance = MagicMock()
            mock_instance.models.generate_content.return_value = MagicMock(
                text=json.dumps(response_dict)
            )
            mock_client.return_value = mock_instance

            return func(*args, **kwargs)
        return wrapper
    return decorator


# ============================================================================
# Generation Mocking
# ============================================================================

def mock_generation(answer: str):
    """Mock response generation.

    Args:
        answer: Generated answer text with citation markers [S1], [S2], etc.

    Returns:
        Decorator that patches app.generation.generator._get_client

    Example:
        @mock_generation(answer="The leave entitlement is 20 days [S1].")
        def test_generation(hr_indexed_docs):
            state = build_workflow().run(question="What is X?")
            assert "20 days" in state["answer"]
    """
    def decorator(func):
        @wraps(func)
        @patch("app.generation.generator._get_client")
        def wrapper(mock_client, *args, **kwargs):
            mock_instance = MagicMock()
            mock_instance.models.generate_content.return_value = MagicMock(text=answer)
            mock_client.return_value = mock_instance

            return func(*args, **kwargs)
        return wrapper
    return decorator


# ============================================================================
# Grounding Verification Mocking
# ============================================================================

def mock_grounding(
    status: str = "supported",
    supported_claims: Optional[List[str]] = None,
    unsupported_claims: Optional[List[str]] = None,
    reasons: Optional[List[str]] = None,
):
    """Mock grounding verification responses.

    Args:
        status: One of "supported", "partially_supported", "unsupported"
        supported_claims: List of claims backed by evidence
        unsupported_claims: List of claims not backed by evidence
        reasons: Explanations for grounding assessment

    Returns:
        Decorator that patches app.generation.grounding._get_client

    Example:
        @mock_grounding(status="supported", supported_claims=["Claim A"])
        def test_grounding(hr_indexed_docs):
            state = build_workflow().run(question="What is X?")
            assert state["grounding_status"] == "supported"
    """
    # Default values
    if supported_claims is None:
        supported_claims = ["All claims are supported"] if status == "supported" else []

    if unsupported_claims is None:
        unsupported_claims = [] if status == "supported" else ["Some claims lack evidence"]

    if reasons is None:
        reason_map = {
            "supported": "All claims directly match source evidence",
            "partially_supported": "Some claims lack complete evidence",
            "unsupported": "Claims contradict or lack source evidence",
        }
        reasons = [reason_map.get(status, "Grounding assessment completed")]

    response_dict = {
        "status": status,
        "supported_claims": supported_claims,
        "unsupported_claims": unsupported_claims,
        "reasons": reasons,
    }

    def decorator(func):
        @wraps(func)
        @patch("app.generation.grounding._get_client")
        def wrapper(mock_client, *args, **kwargs):
            mock_instance = MagicMock()
            mock_instance.models.generate_content.return_value = MagicMock(
                text=json.dumps(response_dict)
            )
            mock_client.return_value = mock_instance

            return func(*args, **kwargs)
        return wrapper
    return decorator


# ============================================================================
# Query Rewriting Mocking
# ============================================================================

def mock_query_rewriter(rewritten_query: Optional[str] = None, reason: Optional[str] = None):
    """Mock query rewriting responses.

    Args:
        rewritten_query: Rewritten query text (defaults to original if None)
        reason: Explanation for rewriting decision

    Returns:
        Decorator that patches app.generation.query_rewriter._get_client

    Example:
        @mock_query_rewriter(rewritten_query="annual leave entitlement policy")
        def test_rewriting(hr_indexed_docs):
            state = build_workflow().run(question="How many days off?")
            assert "annual leave" in state["rewritten_question"]
    """
    def decorator(func):
        @wraps(func)
        @patch("app.generation.query_rewriter._get_client")
        def wrapper(mock_client, *args, **kwargs):
            # Dynamically generate response if needed
            response_dict = {
                "rewritten_query": rewritten_query or "rewritten query",
                "reason": reason or "Query rewritten for better retrieval",
            }

            mock_instance = MagicMock()
            mock_instance.models.generate_content.return_value = MagicMock(
                text=json.dumps(response_dict)
            )
            mock_client.return_value = mock_instance

            return func(*args, **kwargs)
        return wrapper
    return decorator


# ============================================================================
# Comparative Coverage Mocking
# ============================================================================

def mock_comparative_coverage(
    item_a: Optional[str] = None,
    item_b: Optional[str] = None,
    identifiable: bool = True,
    item_a_chunks: Optional[List[str]] = None,
    item_b_chunks: Optional[List[str]] = None,
    coverage_per_chunk: Optional[Dict[str, Dict[str, bool]]] = None,
):
    """Mock comparative coverage assessment.

    Args:
        item_a: First comparison item
        item_b: Second comparison item
        identifiable: Whether both items could be identified
        item_a_chunks: Chunk IDs covering item A
        item_b_chunks: Chunk IDs covering item B
        coverage_per_chunk: Per-chunk coverage dict {chunk_id: {covers_item_a: bool, covers_item_b: bool}}

    Returns:
        Decorator that patches app.generation.comparative_coverage._get_client

    Example:
        @mock_comparative_coverage(
            item_a="annual leave",
            item_b="parental leave",
            item_a_chunks=["hr-c1"],
            item_b_chunks=["hr-c4"],
        )
        def test_comparative(hr_indexed_docs):
            state = build_workflow().run(question="Compare A and B")
            assert state["coverage_status"] == "both_covered"
    """
    def decorator(func):
        @wraps(func)
        @patch("app.generation.comparative_coverage._get_client")
        def wrapper(mock_client, *args, **kwargs):
            # Build item extraction response
            item_response = {
                "item_a": item_a or "Item A",
                "item_b": item_b or "Item B",
                "identifiable": identifiable,
            }

            # Build chunk coverage response
            if coverage_per_chunk:
                chunk_coverage_list = [
                    {
                        "chunk_id": cid,
                        "covers_item_a": cov.get("covers_item_a", False),
                        "covers_item_b": cov.get("covers_item_b", False),
                    }
                    for cid, cov in coverage_per_chunk.items()
                ]
            else:
                # Auto-generate from item_a_chunks and item_b_chunks
                chunk_coverage_list = []
                all_chunk_ids = set(item_a_chunks or []) | set(item_b_chunks or [])
                for cid in all_chunk_ids:
                    chunk_coverage_list.append({
                        "chunk_id": cid,
                        "covers_item_a": cid in (item_a_chunks or []),
                        "covers_item_b": cid in (item_b_chunks or []),
                    })

            coverage_response = {"chunk_coverage": chunk_coverage_list}

            mock_instance = MagicMock()
            # Return different responses based on call order (item extraction first, then coverage)
            mock_instance.models.generate_content.side_effect = [
                MagicMock(text=json.dumps(item_response)),
                MagicMock(text=json.dumps(coverage_response)),
            ]
            mock_client.return_value = mock_instance

            return func(*args, **kwargs)
        return wrapper
    return decorator


# ============================================================================
# Full Stack Mocking (All Providers)
# ============================================================================

def mock_full_workflow(
    classification_kwargs: Optional[Dict[str, Any]] = None,
    generation_answer: Optional[str] = None,
    grounding_kwargs: Optional[Dict[str, Any]] = None,
    rewriter_kwargs: Optional[Dict[str, Any]] = None,
):
    """Mock all provider calls for a complete workflow test.

    This is a convenience decorator that applies all provider mocks at once.

    Args:
        classification_kwargs: Arguments for mock_classification
        generation_answer: Answer text for mock_generation
        grounding_kwargs: Arguments for mock_grounding
        rewriter_kwargs: Arguments for mock_query_rewriter

    Returns:
        Decorator that patches all provider clients

    Example:
        @mock_full_workflow(
            classification_kwargs={"query_type": "factual"},
            generation_answer="The answer is 42 [S1].",
            grounding_kwargs={"status": "supported"},
        )
        def test_full_workflow(hr_indexed_docs):
            state = build_workflow().run(question="What is X?")
            assert "42" in state["answer"]
    """
    def decorator(func):
        # Apply decorators in reverse order (innermost first)
        decorated = func

        if grounding_kwargs is not None:
            decorated = mock_grounding(**grounding_kwargs)(decorated)

        if generation_answer is not None:
            decorated = mock_generation(generation_answer)(decorated)

        if rewriter_kwargs is not None:
            decorated = mock_query_rewriter(**rewriter_kwargs)(decorated)

        if classification_kwargs is not None:
            decorated = mock_classification(**classification_kwargs)(decorated)

        return decorated

    return decorator