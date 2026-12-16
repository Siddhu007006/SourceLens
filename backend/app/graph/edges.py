"""Conditional edge functions for the LangGraph workflow.

Each function inspects the current state and returns the name of the next
node to route to.
"""
from app.core.config import settings
from app.graph.state import GraphState

def route_classification(state: GraphState) -> str:
    """Route based on query classification result.

    Returns "clarification" for ambiguous queries.
    Returns "query_understanding" for factual/procedural/comparative.
    """
    if state.get("clarification_required"):
        return "clarification"
    classification = state.get("query_classification")
    if not classification:
        # Fallback if classification somehow failed
        return "query_understanding"

    # Ambiguous routes to clarification (key used in conditional_edges dict)
    if classification.routing == "clarification":
        return "clarification"
    else:
        return "query_understanding"

def route_context_quality(state: GraphState) -> str:
    """Route after context quality check.

    If context is sufficient ? generate_answer.
    If context is insufficient and retries remain ? rewrite_query (retry).
    If context is insufficient and retries exhausted ? handle_insufficient_context.
    """
    context = state.get("context")
    sufficient = context is not None and len(context.selected_chunks) > 0
    if sufficient:
        return "generate_answer"

    retry_count = state.get("retry_count", 0)
    if retry_count < settings.grounding_max_retries:
        return "rewrite_query"
    return "handle_insufficient_context"

def route_grounding(state: GraphState) -> str:
    """Route after grounding validation.

    Supported and partially_supported answers proceed to response preparation.
    Partially supported answers cite what IS grounded and note gaps explicitly.
    Unsupported answers are retried while retries remain.
    After retries are exhausted, return a safe abstention.
    """
    status = state.get("grounding_status", "unsupported")

    # Both supported and partially_supported proceed to prepare_response
    # partially_supported answers should have appropriate confidence (MODERATE/LOW)
    if status in ("supported", "partially_supported"):
        return "prepare_response"

    # Only unsupported status triggers retry
    retry_count = state.get("retry_count", 0)

    if retry_count < settings.grounding_max_retries:
        return "rewrite_query"

    return "handle_unsupported_grounding"


def route_sufficiency(state: GraphState) -> str:
    """Route after evidence sufficiency check.

    Sufficient or partial evidence: proceed to context quality check then generation.
    Insufficient evidence: handle_insufficient_context (abstain).
    """
    sufficiency_result = state.get("sufficiency_result")
    if not sufficiency_result:
        # Fallback if check failed
        return "handle_insufficient_context"

    sufficiency = sufficiency_result.sufficiency

    # Both sufficient and partial proceed to generation
    # Partial will answer supported parts and acknowledge missing parts
    if sufficiency in ("sufficient", "partial"):
        return "check_context_quality"

    # Insufficient leads to abstention
    return "handle_insufficient_context"

def should_retry(state: GraphState) -> str:
    """Check if we should retry after a failed grounding/insufficient context.

    This is used by the retry increment node to decide whether to loop back
    or go to a terminal node.
    """
    retry_count = state.get("retry_count", 0)
    if retry_count < settings.grounding_max_retries:
        return "retry"
    return "terminal"