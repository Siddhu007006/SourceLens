"""Typed graph state for the LangGraph workflow.

Uses ``TypedDict`` with ``Annotated`` reducers for list fields that
accumulate across nodes.
"""

import operator
from typing import Annotated, List, Optional

from typing_extensions import TypedDict

from app.storage.clarification_state import ClarificationState
from app.agents.clarification import ClarificationDecision

from app.models.query_understanding import QueryClassification
from app.models.workflow import (
    ContextPackage,
    GroundingResult,
    RerankedChunk,
    RetrievedCandidate,
    SufficiencyResult,
    WorkflowEvent,
)


class GraphState(TypedDict, total=False):
    """State object passed between graph nodes.

    Fields:
      original_question: the user's original question (never modified).
      query_classification: structured classification of the query (factual, procedural, comparative, ambiguous).
      rewritten_question: the query used for retrieval (may equal original).
      rewrite_reason: why the query was (or was not) rewritten.
      rewrite_applied: whether rewriting changed the query.
      document_ids: optional scope for document-filtered retrieval.
      retrieved_candidates: candidates from initial vector retrieval.
      reranked_chunks: candidates after reranking.
      context: the final filtered context package.
      answer: the generated answer text.
      citations: source citations for the answer.
      grounding_status: supported | partially_supported | unsupported | insufficient_context.
      grounding_result: detailed grounding check output.
      retry_count: how many retrieval/regeneration retries have occurred.
      events: accumulated workflow-stage events.
      error: error message if the workflow failed.
      request_id: correlation ID for logging.
    """

    original_question: str
    conversation_id: str
    conversation_history: list[dict]
    clarification_required: bool
    clarification_question: Optional[str]
    query_classification: Optional[QueryClassification]
    rewritten_question: str
    rewrite_reason: str
    rewrite_applied: bool
    document_ids: Optional[List[str]]
    retrieved_candidates: List[RetrievedCandidate]
    reranked_chunks: List[RerankedChunk]
    context: Optional[ContextPackage]
    answer: str
    citations: list
    confidence: str = "MODERATE"
    grounding_status: str
    grounding_result: Optional[GroundingResult]
    sufficiency_result: Optional[SufficiencyResult]
    retry_count: int
    events: Annotated[List[WorkflowEvent], operator.add]
    error: Optional[str]
    request_id: str

    # M3.1 Clarification State Fields
    pending_clarification_state: Optional["ClarificationState"] = None
    multi_part_analysis: Optional[dict] = None
    clarification_decision: Optional["ClarificationDecision"] = None
    refined_query: Optional[str] = None
    clarification_cancelled: bool
    original_document_scope: Optional[list[str]] = None