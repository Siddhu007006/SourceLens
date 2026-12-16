"""Query analytics recording module for M4.1.

Captures query execution events and records them to the analytics store.
Integrates with the query workflow to automatically record analytics.
"""
import time
import uuid
import logging
from typing import Optional, Dict, Any, List

from app.storage.analytics import AnalyticsStore
from app.analytics.resolution import ResolutionStatus, classify_resolution
from app.storage.documents import DocumentStore

logger = logging.getLogger("app.analytics.recorder")


class QueryAnalyticsRecorder:
    """Records query execution events for analytics."""

    def __init__(
        self,
        analytics_store: Optional[AnalyticsStore] = None,
        document_store: Optional[DocumentStore] = None,
    ) -> None:
        self.analytics = analytics_store or AnalyticsStore()
        self.document_store = document_store or DocumentStore()

    def record_query(
        self,
        original_query: str,
        conversation_id: Optional[str],
        turn_index: Optional[int],
        document_ids: Optional[List[str]],
        state: Dict[str, Any],
        processing_start_time: Optional[float] = None,
        error_occurred: bool = False,
        is_provider_error: bool = False,
    ) -> Optional[str]:
        """
        Record a query execution event to analytics.

        Args:
            original_query: The original user query
            conversation_id: Conversation ID if applicable
            turn_index: Turn index in conversation
            document_ids: Document IDs used for this query
            state: Complete workflow state
            processing_start_time: Start time for duration calculation
            error_occurred: Whether a system error occurred
            is_provider_error: Whether the error was from an external provider

        Returns:
            event_id if recording succeeded, None otherwise
        """
        try:
            event_id = state.get("request_id") or str(uuid.uuid4())

            # Extract knowledge domain from document scope
            knowledge_domain = self._infer_domain(document_ids)

            # Query classification
            query_type = None
            classification_confidence = None
            if state.get("query_classification"):
                query_type = state["query_classification"].query_type
                classification_confidence = state["query_classification"].confidence

            # Refined query (if rewritten)
            refined_query = state.get("rewritten_question")

            # Resolution path (simplified representation)
            resolution_path = self._build_resolution_path(state)

            # Clarification
            clarification_required = state.get("clarification_required", False)
            clarification_outcome = None
            if clarification_required:
                clarification_outcome = "pending"
            elif state.get("clarification_resolved"):
                clarification_outcome = "resolved"

            # Document scope
            document_scope = {
                "document_id": document_ids[0] if document_ids and len(document_ids) == 1 else None,
                "document_ids": document_ids,
            }

            # Retrieval stage counts
            retrieved_count = len(state.get("retrieved_candidates", []))
            reranked_count = len(state.get("reranked_chunks", []))
            context = state.get("context")
            selected_count = len(context.selected_chunks) if context else 0
            cited_count = len(state.get("citations", []))

            # Retrieval scores
            retrieval_scores = None
            if state.get("retrieved_candidates"):
                retrieval_scores = [
                    c.score for c in state["retrieved_candidates"]
                ]

            # Confidence
            confidence_level = state.get("confidence")
            numeric_confidence_score = state.get("numeric_confidence_score")

            # Grounding
            grounding_status = state.get("grounding_status")

            # Classify resolution status
            resolution_status = classify_resolution(
                clarification_required=clarification_required,
                grounding_status=grounding_status,
                confidence_level=confidence_level,
                numeric_confidence_score=numeric_confidence_score,
                citations_count=cited_count,
                retrieved_count=retrieved_count,
                error_occurred=error_occurred,
                is_provider_error=is_provider_error,
            ).value

            # Processing duration
            processing_duration_ms = None
            if processing_start_time:
                processing_duration_ms = (time.time() - processing_start_time) * 1000

            # Retry and rewrite counts
            retrieval_retry_count = state.get("retry_count", 0)
            query_rewrite_applied = state.get("rewrite_applied", False)

            # Failure category
            failure_category = None
            if error_occurred:
                failure_category = "provider" if is_provider_error else "system"

            # References (for linking back to conversation)
            references = {
                "conversation_id": conversation_id,
                "turn_index": turn_index,
            }

            # Record the event
            success = self.analytics.record_query_event(
                event_id=event_id,
                conversation_id=conversation_id,
                turn_index=turn_index,
                original_query=original_query,
                refined_query=refined_query,
                knowledge_domain=knowledge_domain,
                query_type=query_type,
                classification_confidence=classification_confidence,
                resolution_path=resolution_path,
                clarification_required=clarification_required,
                clarification_outcome=clarification_outcome,
                document_scope=document_scope,
                retrieved_count=retrieved_count,
                reranked_count=reranked_count,
                selected_count=selected_count,
                cited_count=cited_count,
                retrieval_scores=retrieval_scores,
                confidence_level=confidence_level,
                numeric_confidence_score=numeric_confidence_score,
                grounding_status=grounding_status,
                resolution_status=resolution_status,
                processing_duration_ms=processing_duration_ms,
                retrieval_retry_count=retrieval_retry_count,
                query_rewrite_applied=query_rewrite_applied,
                failure_category=failure_category,
                references=references,
            )

            if success:
                logger.debug(f"Recorded analytics event {event_id}")
                return event_id
            else:
                logger.warning(f"Failed to record analytics event {event_id}")
                return None

        except Exception as exc:
            logger.error(f"Error recording query analytics: {exc}")
            return None

    def _infer_domain(self, document_ids: Optional[List[str]]) -> Optional[str]:
        """
        Infer knowledge domain from document IDs.

        If all documents have the same domain, use that.
        If mixed or no documents, return None (unknown/unclassified).
        """
        if not document_ids:
            return None

        domains = set()
        for doc_id in document_ids:
            domain = self.analytics.get_document_domain(doc_id)
            if domain:
                domains.add(domain)

        # If all documents have the same domain, use it
        if len(domains) == 1:
            return domains.pop()

        # Mixed or no domains = unknown
        return None

    def _build_resolution_path(self, state: Dict[str, Any]) -> str:
        """Build a simplified resolution path string from workflow state."""
        path_parts = []

        if state.get("rewrite_applied"):
            path_parts.append("rewrite")

        if state.get("clarification_required"):
            path_parts.append("clarification")
            return " -> ".join(path_parts)

        path_parts.append("retrieve")

        if state.get("reranked_chunks"):
            path_parts.append("rerank")

        path_parts.append("generate")

        if state.get("grounding_status"):
            path_parts.append("ground")

        return " -> ".join(path_parts)

    def record_document_domain(
        self,
        document_id: str,
        domain: Optional[str],
    ) -> bool:
        """
        Set the knowledge domain for a document.

        Args:
            document_id: Document ID
            domain: Domain name (e.g., "HR", "IT Support", "Academic") or None to clear

        Returns:
            True if successful, False otherwise
        """
        return self.analytics.set_document_domain(document_id, domain)

    def get_document_domain(self, document_id: str) -> Optional[str]:
        """Get the knowledge domain for a document."""
        return self.analytics.get_document_domain(document_id)