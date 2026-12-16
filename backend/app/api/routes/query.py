"""Knowledge-base query endpoint."""
from typing import Optional
import time

from fastapi import APIRouter, HTTPException

from app.core.exceptions import EmptyQueryError, QueryTooLongError
from app.core.logging import log_event, new_request_id
from app.generation.confidence import calculate_confidence_with_score
from app.generation.transparency_builder import build_transparency_panel
from app.graph.workflow import build_workflow
from app.models.requests import QueryRequest
from app.models.responses import QueryResponse, RetrievalMetadata, TransparencyPanel
from app.storage.conversation_manager import ConversationManager
from app.analytics.recorder import QueryAnalyticsRecorder

router = APIRouter()


@router.post("/query", response_model=QueryResponse)
def query(req: QueryRequest) -> QueryResponse:
    request_id = new_request_id()
    log_event("Query received", request_id=request_id, question=req.question)

    # Initialize analytics recorder
    analytics_recorder = QueryAnalyticsRecorder()
    processing_start_time = time.time()

    try:
        document_ids = None
        if req.document_id:
            document_ids = [req.document_id]
        elif req.document_ids:
            document_ids = req.document_ids

        state = build_workflow().run(
            question=req.question,
            document_ids=document_ids,
            request_id=request_id,
            conversation_id=req.conversation_id,
        )
        context = state.get("context")
        metadata = RetrievalMetadata(
            candidate_count=len(state.get("retrieved_candidates", [])),
            reranked_count=len(state.get("reranked_chunks", [])),
            selected_count=len(context.selected_chunks) if context else 0,
            rewrite_applied=state.get("rewrite_applied", False),
            rewritten_query=state.get("rewritten_question"),
            rewrite_reason=state.get("rewrite_reason"),
            retry_count=state.get("retry_count", 0),
        )

        # M3.4: Build transparency panel if requested
        transparency: Optional[TransparencyPanel] = None
        if req.include_transparency and not state.get("clarification_required", False):
            try:
                transparency = build_transparency_panel(
                    retrieved_candidates=state.get("retrieved_candidates", []),
                    reranked_chunks=state.get("reranked_chunks", []),
                    selected_chunks=context.selected_chunks if context else [],
                    answer=state.get("answer", ""),
                    citations=state.get("citations", []),
                    events=state.get("events", []),
                )
            except Exception as exc:
                log_event(
                    "Transparency panel build failed",
                    level="WARNING",
                    request_id=request_id,
                    error=str(exc),
                )

        # Calculate both categorical and numeric confidence
        context = state.get("context")
        if context and context.selected_chunks:
            query_type_str = state.get("query_classification").query_type if state.get("query_classification") else None
            comparative_coverage = state.get("comparative_coverage")
            confidence_level, confidence_score = calculate_confidence_with_score(
                context.selected_chunks,
                query_type_str,
                state.get("grounding_status", "unsupported"),
                comparative_coverage,
            )
            # Store numeric confidence in state for analytics recording
            state["numeric_confidence_score"] = confidence_score
        else:
            confidence_level = state.get("confidence", "MODERATE")
            confidence_score = None
            state["numeric_confidence_score"] = None

        response = QueryResponse(
            conversation_id=state.get("conversation_id"),
            clarification_required=state.get("clarification_required", False),
            answer=state.get("answer", ""),
            citations=state.get("citations", []),
            confidence=confidence_level,
            answer_confidence_score=confidence_score,
            grounding_status=state.get("grounding_status", "unsupported"),
            query_type=state.get("query_classification").query_type if state.get("query_classification") else None,
            query_classification_confidence=state.get("query_classification").confidence if state.get("query_classification") else None,
            retrieval_metadata=metadata,
            transparency=transparency,
        )

        # Save complete response for conversation restoration including request document scope
        if response.conversation_id:
            try:
                manager = ConversationManager()
                # Get current turn count for this conversation
                detail = manager.get_conversation_detail(response.conversation_id)
                turn_index = len(detail["turns"]) if detail else 0

                # Enhance response with request document scope before saving
                response_dict = response.model_dump()
                response_dict["_request_document_scope"] = {
                    "document_id": req.document_id,
                    "document_ids": req.document_ids
                }

                # Save complete response
                manager.save_response(
                    conversation_id=response.conversation_id,
                    turn_index=turn_index,
                    question=req.question,
                    response_dict=response_dict
                )

                # Update metadata
                manager.create_or_update_metadata(
                    conversation_id=response.conversation_id,
                    increment_messages=True
                )
            except Exception as exc:
                log_event(
                    "Failed to save conversation response",
                    level="WARNING",
                    request_id=request_id,
                    error=str(exc),
                )

        # Record analytics (separate from conversation persistence)
        try:
            # Get turn index for analytics
            detail = manager.get_conversation_detail(response.conversation_id)
            turn_index = len(detail["turns"]) - 1 if detail else 0

            analytics_recorder.record_query(
                original_query=req.question,
                conversation_id=response.conversation_id,
                turn_index=turn_index,
                document_ids=document_ids,
                state=state,
                processing_start_time=processing_start_time,
                error_occurred=False,
                is_provider_error=False,
            )
        except Exception as exc:
            log_event(
                "Failed to record query analytics",
                level="WARNING",
                request_id=request_id,
                error=str(exc),
            )

        return response

    except EmptyQueryError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except QueryTooLongError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        log_event(
            "Query processing failed",
            level="ERROR",
            request_id=request_id,
            error=str(exc),
            error_type=type(exc).__name__,
        )

        # Record analytics for error case
        try:
            exc_str = str(exc).lower()
            is_provider_error = (
                "rate limit" in exc_str or
                "quota" in exc_str or
                "503" in exc_str or
                "unavailable" in exc_str or
                "high demand" in exc_str or
                "provider" in exc_str
            )
            analytics_recorder.record_query(
                original_query=req.question,
                conversation_id=req.conversation_id,
                turn_index=None,
                document_ids=document_ids,
                state={},
                processing_start_time=processing_start_time,
                error_occurred=True,
                is_provider_error=is_provider_error,
            )
        except Exception as analytics_exc:
            log_event(
                "Failed to record error analytics",
                level="WARNING",
                request_id=request_id,
                error=str(analytics_exc),
            )

        raise HTTPException(status_code=500, detail=f"Internal server error: {type(exc).__name__}")