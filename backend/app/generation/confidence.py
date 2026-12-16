"""Confidence calculation for generated answers.

This module implements a Decision Tree algorithm for calculating confidence levels
based on evidence quality, query type, and grounding status.

The confidence level indicates how reliably the answer is supported by evidence:
  - HIGH: Strong evidence with appropriate coverage for query type
  - MODERATE: Adequate evidence but with some gaps or caveats
  - LOW: Weak or insufficient evidence; answer may be uncertain

Design Notes:
  - FAISS scores are cosine similarity measures [-1.0, 1.0], NOT probabilities
  - Scores are categorized: strong (≥0.6), moderate (0.4-0.6), weak (<0.4)
  - Thresholds are configurable via settings.py for adaptability
  - Grounding status is a hard constraint (unsupported → LOW, partial → cap at MODERATE)
  - Query type determines evidence requirements (factual < procedural, comparative most strict)
  - This is a heuristic and should not be treated as a guarantee of answer accuracy
  - Numeric answer confidence (0-1) is derived from the same evidence signals as categorical confidence
"""

import logging
from typing import List, Optional, Tuple

from app.core.config import settings
from app.models.workflow import RerankedChunk

logger = logging.getLogger("app.confidence")


def _categorize_faiss_scores(chunks: List[RerankedChunk]) -> tuple[int, int, int]:
    """Categorize FAISS scores into strength levels.

    Args:
        chunks: List of reranked chunks with scores

    Returns:
        Tuple of (strong_count, moderate_count, weak_count)
    """
    strong_count = 0
    moderate_count = 0
    weak_count = 0

    for chunk in chunks:
        score = chunk.score
        if score >= settings.confidence_faiss_strong_threshold:
            strong_count += 1
        elif score >= settings.confidence_faiss_moderate_threshold:
            moderate_count += 1
        else:
            weak_count += 1

    return strong_count, moderate_count, weak_count


def _get_best_score(chunks: List[RerankedChunk]) -> float:
    """Get the highest FAISS score from chunks.

    Args:
        chunks: List of reranked chunks with scores

    Returns:
        Maximum score, or 0.0 if no chunks
    """
    if not chunks:
        return 0.0
    return max(chunk.score for chunk in chunks)


def calculate_confidence_with_score(
    chunks: List[RerankedChunk],
    query_type: Optional[str],
    grounding_status: str,
    comparative_coverage: Optional[str] = None,
) -> Tuple[str, float]:
    """Calculate both categorical confidence level and numeric score for an answer.

    Returns a tuple of (categorical_level, numeric_score) where:
    - categorical_level: "HIGH", "MODERATE", or "LOW"
    - numeric_score: Normalized evidence-support score between 0.0 and 1.0

    The numeric score is derived from the same evidence signals as the categorical level:
    - FAISS cosine similarity (best score and score distribution)
    - Grounding status (supported, partially_supported, unsupported)
    - Chunk count and quality (strong/moderate/weak categorization)
    - Query type requirements (coverage, multi-step, both-sides comparison)

    Scoring methodology:
    - Empty chunks: 0.0 (no evidence)
    - Unsupported grounding: 0.0-0.2 range (forced low)
    - Partially supported: Capped at 0.6 max
    - Fully supported: 0.3-1.0 range based on evidence quality
    - Factual: Primarily based on best FAISS score (0.5-1.0 for HIGH confidence)
    - Procedural: Based on best score and chunk coverage (0.4-0.8 for HIGH confidence)
    - Comparative: Based on best score and both-sides coverage (0.5-0.9 for HIGH confidence)
    - Default: Generic scoring (0.3-0.8 for HIGH confidence)

    The score represents evidence-support strength, NOT a probability of correctness.

    Args:
        chunks: List of reranked chunks used to generate answer
        query_type: Query type (factual, procedural, comparative, or None)
        grounding_status: Grounding verification result (supported, partially_supported, unsupported, error)
        comparative_coverage: For comparative queries, whether both sides are covered

    Returns:
        Tuple of (categorical_level, numeric_score)
    """
    # Empty chunks → LOW confidence, 0.0 score
    if not chunks:
        logger.debug("Confidence: empty chunks → LOW, score=0.0")
        return "LOW", 0.0

    # Unsupported grounding → LOW confidence, very low score
    if grounding_status == "unsupported":
        logger.debug("Confidence: unsupported grounding → LOW, score=0.1")
        return "LOW", 0.1

    # Partially supported → LOW or MODERATE confidence, capped score
    if grounding_status == "partially_supported":
        score = _calculate_numeric_score(
            chunks, query_type, grounding_status, comparative_coverage
        )
        # Cap partially supported at MODERATE level (max 0.6)
        score = min(score, 0.6)
        categorical = "MODERATE" if score >= 0.4 else "LOW"
        logger.debug(f"Confidence: partially_supported → {categorical}, score={score:.2f} (capped)")
        return categorical, score

    # Fully supported → calculate based on evidence quality
    score = _calculate_numeric_score(
        chunks, query_type, grounding_status, comparative_coverage
    )
    categorical = calculate_confidence(
        chunks, query_type, grounding_status, comparative_coverage
    )
    logger.debug(f"Confidence: supported → {categorical}, score={score:.2f}")
    return categorical, score


def _calculate_numeric_score(
    chunks: List[RerankedChunk],
    query_type: Optional[str],
    grounding_status: str,
    comparative_coverage: Optional[str] = None,
) -> float:
    """Calculate numeric evidence-support score (0.0-1.0).

    The score is derived from FAISS cosine similarity, chunk quality, and query-type requirements.
    """
    best_score = _get_best_score(chunks)
    strong_count, moderate_count, weak_count = _categorize_faiss_scores(chunks)
    total_chunks = len(chunks)

    # Base score from best FAISS similarity (normalized to 0-1 range)
    # FAISS scores are cosine similarity, typically 0.5-0.9 for relevant chunks
    # We normalize: 0.5 threshold → 0.0 base, 1.0 → 1.0 base
    base_score = max(0.0, (best_score - 0.5) / 0.5)

    # Adjust for chunk quality distribution
    quality_factor = (strong_count + 0.5 * moderate_count) / max(1, total_chunks)

    # Adjust for query-type requirements
    if query_type == "comparative":
        if comparative_coverage != "both_covered":
            return 0.2  # Low score if not both sides covered
        # Comparative requires both sides: penalize if insufficient chunks
        coverage_factor = min(1.0, total_chunks / 2.0)
        return min(0.9, base_score * quality_factor * coverage_factor)

    elif query_type == "procedural":
        # Procedural requires multiple chunks for step coverage
        coverage_factor = min(1.0, total_chunks / 3.0)
        return min(0.8, base_score * quality_factor * coverage_factor)

    elif query_type == "factual":
        # Factual can be answered with single strong chunk
        # Penalize only if best score is moderate or weak
        return min(1.0, base_score * quality_factor)

    else:  # Default/fallback
        # Generic scoring: penalize if very few chunks
        coverage_factor = min(1.0, total_chunks / 2.0)
        return min(0.8, base_score * quality_factor * coverage_factor)


def calculate_confidence(
    chunks: List[RerankedChunk],
    query_type: Optional[str],
    grounding_status: str,
    comparative_coverage: Optional[str] = None,
) -> str:
    """Calculate confidence level for an answer based on evidence.

    Uses a Decision Tree algorithm that considers:
    1. Chunk existence (empty → LOW)
    2. FAISS score categorization (strong/moderate/weak)
    3. Grounding status (unsupported → LOW, partial → cap at MODERATE)
    4. Query type (factual/procedural/comparative with specific requirements)
    5. Number of chunks and coverage

    Args:
        chunks: List of reranked chunks used to generate answer
        query_type: Query type (factual, procedural, comparative, or None)
        grounding_status: Grounding verification result (supported, partially_supported, unsupported, error)

    Returns:
        Confidence level: "HIGH", "MODERATE", or "LOW"

    Note:
        Confidence is a heuristic and should not be treated as a guarantee.
        FAISS scores are similarity measures, not probabilities.
    """
    # Empty chunks → LOW confidence (no evidence)
    if not chunks:
        logger.debug("Confidence: empty chunks → LOW")
        return "LOW"

    # Unsupported grounding → LOW confidence (forced)
    if grounding_status == "unsupported":
        logger.debug(f"Confidence: unsupported grounding → LOW (forced)")
        return "LOW"

    best_score = _get_best_score(chunks)
    strong_count, moderate_count, weak_count = _categorize_faiss_scores(chunks)
    total_chunks = len(chunks)

    # Query-type-specific confidence logic
    if query_type == "comparative":
        return _calculate_confidence_comparative(
            best_score, total_chunks, strong_count, grounding_status, comparative_coverage
        )
    elif query_type == "procedural":
        return _calculate_confidence_procedural(
            best_score, total_chunks, strong_count, moderate_count, grounding_status
        )
    elif query_type == "factual":
        return _calculate_confidence_factual(
            best_score, total_chunks, strong_count, grounding_status
        )
    else:
        # Fallback for None, "ambiguous", or unknown types
        return _calculate_confidence_default(
            best_score, total_chunks, grounding_status
        )


def _calculate_confidence_factual(
    best_score: float,
    total_chunks: int,
    strong_count: int,
    grounding_status: str,
) -> str:
    """Calculate confidence for factual queries.

    Factual queries can be answered with a single strong piece of evidence.

    HIGH: best_score ≥ 0.8 AND supported
           OR best_score ≥ 0.6 AND strong_count ≥ 1 AND supported
    MODERATE: best_score ≥ 0.4 AND (supported OR partially_supported)
    LOW: otherwise
    """
    # HIGH confidence: single very strong source or strong multi-source
    if best_score >= settings.confidence_factual_strong_threshold:
        if grounding_status == "supported":
            logger.debug(
                f"Confidence FACTUAL: best_score={best_score:.2f} ≥ 0.8, supported → HIGH"
            )
            return "HIGH"

    if best_score >= settings.confidence_factual_moderate_threshold and strong_count >= 1:
        if grounding_status == "supported":
            logger.debug(
                f"Confidence FACTUAL: best_score={best_score:.2f} ≥ 0.6, strong_count={strong_count}, supported → HIGH"
            )
            return "HIGH"

    # MODERATE confidence: good score with partial grounding
    if best_score >= settings.confidence_factual_moderate_threshold:
        if grounding_status in ("supported", "partially_supported"):
            logger.debug(
                f"Confidence FACTUAL: best_score={best_score:.2f} ≥ 0.6, grounding={grounding_status} → MODERATE"
            )
            return "MODERATE"

    # LOW: weak evidence or low scores
    logger.debug(
        f"Confidence FACTUAL: best_score={best_score:.2f}, total={total_chunks}, grounding={grounding_status} → LOW"
    )
    return "LOW"


def _calculate_confidence_procedural(
    best_score: float,
    total_chunks: int,
    strong_count: int,
    moderate_count: int,
    grounding_status: str,
) -> str:
    """Calculate confidence for procedural queries.

    Procedural queries require coverage of multiple steps.

    HIGH: total_chunks ≥ 3 AND best_score ≥ 0.7 AND supported
    MODERATE: total_chunks ≥ 2 AND best_score ≥ 0.5 AND (supported OR partially_supported)
    LOW: insufficient chunks or weak evidence
    """
    # Minimum chunk requirement (need at least 2 chunks for steps)
    if total_chunks < settings.confidence_procedural_min_chunks:
        logger.debug(
            f"Confidence PROCEDURAL: total_chunks={total_chunks} < {settings.confidence_procedural_min_chunks} → LOW"
        )
        return "LOW"

    total_good_chunks = strong_count + moderate_count

    # HIGH confidence: strong coverage of steps
    if (
        total_chunks >= 3
        and best_score >= settings.confidence_procedural_strong_threshold
        and grounding_status == "supported"
    ):
        logger.debug(
            f"Confidence PROCEDURAL: total={total_chunks} ≥ 3, best_score={best_score:.2f} ≥ 0.7, supported → HIGH"
        )
        return "HIGH"

    # MODERATE confidence: adequate coverage
    if (
        total_chunks >= settings.confidence_procedural_min_chunks
        and best_score >= settings.confidence_procedural_moderate_threshold
        and grounding_status in ("supported", "partially_supported")
    ):
        logger.debug(
            f"Confidence PROCEDURAL: total={total_chunks}, best_score={best_score:.2f} ≥ 0.5, grounding={grounding_status} → MODERATE"
        )
        return "MODERATE"

    # LOW: weak evidence or insufficient steps
    logger.debug(
        f"Confidence PROCEDURAL: total={total_chunks}, best_score={best_score:.2f}, grounding={grounding_status} → LOW"
    )
    return "LOW"


def _calculate_confidence_comparative(
    best_score: float,
    total_chunks: int,
    strong_count: int,
    grounding_status: str,
    comparative_coverage: Optional[str] = None,
) -> str:
    """Calculate confidence for comparative queries.

    Comparative queries MUST have evidence for BOTH items being compared.
    Coverage is explicitly validated via comparative_coverage assessment.

    HIGH: coverage == "both_covered" AND best_score ≥ 0.6 AND supported
    MODERATE: coverage == "both_covered" AND best_score ≥ 0.4 AND (supported OR partial)
    LOW: coverage != "both_covered" OR weak evidence

    Coverage values:
      - both_covered: Evidence for both comparison items ✅
      - item_a_only: Evidence only for first item ❌
      - item_b_only: Evidence only for second item ❌
      - neither: No evidence for either item ❌
      - unidentifiable: Could not identify comparison items ❌
      - None: Coverage assessment not performed ❌
    """
    # Coverage check is mandatory for comparative queries
    if comparative_coverage != "both_covered":
        logger.debug(
            f"Confidence COMPARATIVE: coverage={comparative_coverage} (not both_covered) → LOW"
        )
        return "LOW"

    # Both items covered: now check score and grounding
    if (
        best_score >= settings.confidence_faiss_strong_threshold
        and total_chunks >= 2
        and grounding_status == "supported"
    ):
        logger.debug(
            f"Confidence COMPARATIVE: both_covered, best_score={best_score:.2f} ≥ 0.6, supported → HIGH"
        )
        return "HIGH"

    # MODERATE: both covered with adequate evidence
    if (
        best_score >= settings.confidence_faiss_moderate_threshold
        and total_chunks >= 2
        and grounding_status in ("supported", "partially_supported")
    ):
        logger.debug(
            f"Confidence COMPARATIVE: both_covered, best_score={best_score:.2f} ≥ 0.4, grounding={grounding_status} → MODERATE"
        )
        return "MODERATE"

    # LOW: weak evidence even with both items covered
    logger.debug(
        f"Confidence COMPARATIVE: both_covered but weak evidence (best={best_score:.2f}) → LOW"
    )
    return "LOW"


def _calculate_confidence_default(
    best_score: float,
    total_chunks: int,
    grounding_status: str,
) -> str:
    """Calculate confidence for queries without type information.

    Falls back to generic rules when query_type is None or "ambiguous".

    HIGH: best_score ≥ 0.7 AND total ≥ 2 AND supported
    MODERATE: best_score ≥ 0.4 AND total ≥ 2 AND (supported OR partially_supported)
    LOW: otherwise
    """
    # HIGH: strong evidence from multiple sources
    if best_score >= 0.7 and total_chunks >= 2 and grounding_status == "supported":
        logger.debug(
            f"Confidence DEFAULT: best_score={best_score:.2f} ≥ 0.7, total={total_chunks}, supported → HIGH"
        )
        return "HIGH"

    # MODERATE: adequate evidence
    if (
        best_score >= settings.confidence_faiss_moderate_threshold
        and total_chunks >= 2
        and grounding_status in ("supported", "partially_supported")
    ):
        logger.debug(
            f"Confidence DEFAULT: best_score={best_score:.2f} ≥ 0.4, total={total_chunks}, grounding={grounding_status} → MODERATE"
        )
        return "MODERATE"

    # LOW: weak or insufficient evidence
    logger.debug(
        f"Confidence DEFAULT: best_score={best_score:.2f}, total={total_chunks}, grounding={grounding_status} → LOW"
    )
    return "LOW"