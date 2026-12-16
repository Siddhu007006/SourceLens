"""Milestone 2 LangGraph orchestration for the five knowledge-retrieval agents.

Updated with structured query classification that routes ambiguous queries
to clarification before retrieval.
"""
from typing import Optional
from langgraph.graph import END, START, StateGraph

from app.core.config import settings
from app.core.logging import log_event
from app.graph.edges import route_classification, route_context_quality, route_grounding, route_sufficiency
from app.graph.nodes import (
    check_context_quality,
    check_evidence_sufficiency,
    check_grounding_node,
    classify_query_node,
    clarification_check,
    filter_context,
    generate_answer_node,
    handle_clarification,
    handle_insufficient_context,
    handle_unsupported_grounding,
    load_conversation,
    prepare_response,
    process_clarification_response,
    rerank_candidates,
    retrieve_candidates,
    rewrite_query,
    save_conversation,
    validate_query,
)
from app.graph.state import GraphState


def _increment_retry(state: GraphState) -> dict:
    return {"retry_count": state.get("retry_count", 0) + 1}


def build_graph():
    """Create the orchestration graph and connect its conditional paths.

    Flow:
      1. Load conversation history
      2. Validate query (empty, too long)
      3. Classify query (factual, procedural, comparative, ambiguous)
      4. Route based on classification:
         - Ambiguous ? Clarification ? Save & End
         - Otherwise ? Query Understanding ? Retrieval ? Generation ? Grounding ? Response
    """
    graph = StateGraph(GraphState)

    # Add all nodes
    graph.add_node("load_conversation", load_conversation)
    graph.add_node("validate_query", validate_query)
    graph.add_node("process_clarification_response", process_clarification_response)
    graph.add_node("classify_query", classify_query_node)
    graph.add_node("handle_clarification", handle_clarification)
    graph.add_node("query_understanding", rewrite_query)
    graph.add_node("retrieve_candidates", retrieve_candidates)
    graph.add_node("rerank_candidates", rerank_candidates)
    graph.add_node("filter_context", filter_context)
    graph.add_node("check_evidence_sufficiency", check_evidence_sufficiency)
    graph.add_node("check_context_quality", check_context_quality)
    graph.add_node("generate_answer", generate_answer_node)
    graph.add_node("check_grounding", check_grounding_node)
    graph.add_node("prepare_response", prepare_response)
    graph.add_node("handle_insufficient_context", handle_insufficient_context)
    graph.add_node("handle_unsupported_grounding", handle_unsupported_grounding)
    graph.add_node("increment_retry", _increment_retry)
    graph.add_node("save_conversation", save_conversation)

    # Build edge sequence: load conversation ? (clarification response OR validate) ? classify ? route
    graph.add_edge(START, "validate_query")
    graph.add_edge("validate_query", "load_conversation")

    # Route after load_conversation: if pending clarification state exists, process response first
    graph.add_conditional_edges(
        "load_conversation",
        lambda state: "process_clarification_response" if state.get("pending_clarification_state") else "classify_query",
        {
            "process_clarification_response": "process_clarification_response",
            "classify_query": "classify_query",
        },
    )

    # After processing clarification response, check if still needs clarification or proceed to classification
    # Refined queries must be reclassified to ensure they are no longer ambiguous
    graph.add_conditional_edges(
        "process_clarification_response",
        lambda state: "save_conversation" if state.get("clarification_cancelled") else ("handle_clarification" if state.get("clarification_required") else "classify_query"),
        {
            "handle_clarification": "handle_clarification",
            "classify_query": "classify_query",
            "save_conversation": "save_conversation",
        },
    )

    # Route based on classification result
    graph.add_conditional_edges(
        "classify_query",
        route_classification,
        {
            "clarification": "handle_clarification",
            "query_understanding": "query_understanding",
        },
    )

    # Main retrieval/generation path
    graph.add_edge("query_understanding", "retrieve_candidates")
    graph.add_edge("retrieve_candidates", "rerank_candidates")
    graph.add_edge("rerank_candidates", "filter_context")
    graph.add_edge("filter_context", "check_evidence_sufficiency")
    graph.add_conditional_edges(
        "check_evidence_sufficiency",
        route_sufficiency,
        {
            "check_context_quality": "check_context_quality",
            "handle_insufficient_context": "handle_insufficient_context",
        },
    )
    graph.add_conditional_edges(
        "check_context_quality",
        route_context_quality,
        {
            "generate_answer": "generate_answer",
            "rewrite_query": "increment_retry",
            "handle_insufficient_context": "handle_insufficient_context",
        },
    )
    graph.add_edge("increment_retry", "query_understanding")
    graph.add_edge("generate_answer", "check_grounding")
    graph.add_conditional_edges(
        "check_grounding",
        route_grounding,
        {
            "prepare_response": "prepare_response",
            "rewrite_query": "increment_retry",
            "handle_unsupported_grounding": "handle_unsupported_grounding",
        },
    )

    # Terminal edges: all paths end at save_conversation ? END
    graph.add_edge("prepare_response", "save_conversation")
    graph.add_edge("handle_clarification", "save_conversation")
    graph.add_edge("handle_insufficient_context", "save_conversation")
    graph.add_edge("handle_unsupported_grounding", "save_conversation")
    graph.add_edge("save_conversation", END)
    return graph.compile()


class QueryWorkflow:
    """Execute one query through the milestone-defined agent workflow."""

    def __init__(self) -> None:
        self._compiled = build_graph()

    def run(
        self,
        question: str,
        document_ids: Optional[list[str]] = None,
        request_id: Optional[str] = None,
        conversation_id: Optional[str] = None,
    ) -> GraphState:
        import uuid

        rid = request_id or str(uuid.uuid4())
        cid = conversation_id or str(uuid.uuid4())
        initial_state: GraphState = {
            "original_question": question,
            "conversation_id": cid,
            "document_ids": document_ids,
            "retry_count": 0,
            "events": [],
            "request_id": rid,
        }
        log_event("Workflow started", request_id=rid, stage="workflow")
        # Set recursion limit to accommodate retry loops
        # Base: ~10 nodes, per-retry: ~8 nodes, max 2 retries, terminal: ~3 nodes
        # Total: ~29 nodes. Set to 50 for headroom.
        config = {"recursion_limit": 50}
        try:
            final_state = self._compiled.invoke(initial_state, config=config)
            log_event("Workflow completed", request_id=rid, stage="workflow")
            return final_state
        except Exception as exc:
            log_event(
                "Workflow failed",
                level="ERROR",
                request_id=rid,
                stage="workflow",
                error=str(exc),
                error_type=type(exc).__name__,
            )
            raise


def build_workflow() -> QueryWorkflow:
    return QueryWorkflow()