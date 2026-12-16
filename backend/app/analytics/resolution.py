"""Resolution outcome classification for M4.1 analytics.

Defines clear analytics outcomes covering successful, partial, and failed resolutions.
Distinguishes final resolution status from confidence and grounding indicators.
"""
from typing import Optional
from enum import Enum


class ResolutionStatus(str, Enum):
    """Final resolution status for a query."""
    SUCCESSFULLY_RESOLVED = "successfully_resolved"
    PARTIALLY_SUPPORTED = "partially_supported"
    LOW_CONFIDENCE = "low_confidence"
    INSUFFICIENT_EVIDENCE = "insufficient_evidence"
    UNANSWERED = "unanswered"
    CLARIFICATION_REQUIRED = "clarification_required"
    # CLARIFICATION_RESOLVED status is reserved for future implementation
    # It would track when a clarification request was successfully resolved and the query reprocessed
    SYSTEM_FAILURE = "system_failure"
    PROVIDER_FAILURE = "provider_failure"


def classify_resolution(
    clarification_required: bool,
    grounding_status: Optional[str],
    confidence_level: Optional[str],
    numeric_confidence_score: Optional[float],
    citations_count: int,
    retrieved_count: int,
    error_occurred: bool = False,
    is_provider_error: bool = False,
) -> ResolutionStatus:
    """
    Classify the final resolution status of a query.

    This classification is distinct from confidence and grounding indicators.
    It focuses on whether the query was successfully answered from the knowledge base.

    Args:
        clarification_required: Whether clarification was needed
        grounding_status: Grounding status from the grounding checker
        confidence_level: Categorical confidence level (HIGH/MODERATE/LOW)
        numeric_confidence_score: Numeric evidence-support score (0.0-1.0)
        citations_count: Number of citations in the response
        retrieved_count: Number of chunks retrieved
        error_occurred: Whether a system error occurred
        is_provider_error: Whether the error was from an external provider (e.g., API rate limit)

    Returns:
        ResolutionStatus enum value
    """
    # System and provider failures take precedence
    if error_occurred:
        if is_provider_error:
            return ResolutionStatus.PROVIDER_FAILURE
        return ResolutionStatus.SYSTEM_FAILURE

    # Clarification states
    if clarification_required:
        return ResolutionStatus.CLARIFICATION_REQUIRED

    # Check if clarification was resolved (would be set in the workflow state)
    # This is a placeholder - actual resolution tracking would require state persistence
    # For now, if not required, we proceed with normal classification

    # No citations and no retrieved chunks = insufficient evidence
    if citations_count == 0 and retrieved_count == 0:
        return ResolutionStatus.INSUFFICIENT_EVIDENCE

    # Check grounding status
    if grounding_status == "insufficient_context":
        return ResolutionStatus.INSUFFICIENT_EVIDENCE

    if grounding_status == "unsupported":
        return ResolutionStatus.UNANSWERED

    if grounding_status == "partially_supported":
        return ResolutionStatus.PARTIALLY_SUPPORTED

    # Check confidence levels
    if confidence_level == "LOW":
        # If numeric score is available, use a more nuanced threshold
        if numeric_confidence_score is not None:
            if numeric_confidence_score < 0.3:
                return ResolutionStatus.INSUFFICIENT_EVIDENCE
            return ResolutionStatus.LOW_CONFIDENCE
        return ResolutionStatus.LOW_CONFIDENCE

    # High or moderate confidence with supported grounding = successfully resolved
    if grounding_status == "supported" and confidence_level in ("HIGH", "MODERATE"):
        return ResolutionStatus.SUCCESSFULLY_RESOLVED

    # Default fallback
    if citations_count > 0:
        return ResolutionStatus.PARTIALLY_SUPPORTED

    return ResolutionStatus.UNANSWERED


def is_knowledge_gap_candidate(status: ResolutionStatus) -> bool:
    """
    Determine if a resolution status indicates a potential knowledge gap.

    Provider failures, system failures, and clarification requirements are NOT
    considered knowledge gaps because they don't indicate missing information.

    Args:
        status: ResolutionStatus to check

    Returns:
        True if this status could indicate a knowledge gap
    """
    gap_candidates = {
        ResolutionStatus.INSUFFICIENT_EVIDENCE,
        ResolutionStatus.UNANSWERED,
        ResolutionStatus.LOW_CONFIDENCE,
        ResolutionStatus.PARTIALLY_SUPPORTED,
    }
    return status in gap_candidates