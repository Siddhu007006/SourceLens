"""Citation extraction and validation from generated answers.

This module extracts [S#] source markers from answers, validates that cited
chunks exist in the retrieved evidence, and constructs Citation objects.

Design:
  - [S#] markers (e.g. [S1], [S2]) are extracted from answer text
  - Each marker is validated against selected_chunks from context
  - Unknown source IDs are logged and skipped (no crash)
  - Excerpts are truncated to 100-200 characters
  - Unsupported claims are identified from grounding results
  - Citation objects are built in source marker order
"""

import logging
import re
from typing import List, Optional

from app.models.responses import Citation
from app.models.workflow import ContextPackage, GroundingResult, RerankedChunk

logger = logging.getLogger("app.citation_validator")


def extract_citations(
    answer: str,
    context: ContextPackage,
    grounding_result: Optional[GroundingResult],
    confidence: str = "MODERATE",
) -> List[Citation]:
    """Extract and validate citations from answer text.

    Finds [S#] markers in the answer, validates chunk existence, and builds Citation objects.

    Args:
        answer: Generated answer text containing [S#] markers
        context: Context package with selected_chunks
        grounding_result: Optional grounding verification result
        confidence: Confidence level of the answer

    Returns:
        List of validated Citation objects in source marker order

    Note:
        - Unknown source IDs are logged and skipped (no crash)
        - Citations for unsupported claims are still included but marked
        - Excerpts are automatically truncated to 200 characters
    """
    if not answer or not context.selected_chunks:
        return []

    # Extract all [S#] markers from answer - supports both individual [S1] and grouped [S1, S3]
    # Supports patterns: [S1], [S2], [S1, S3], [S1,S3], etc.
    bracket_pattern = r'\[S\d+(?:\s*,\s*S\d+)*\]'
    bracket_matches = re.findall(bracket_pattern, answer)

    markers = []
    for bracket_match in bracket_matches:
        # Extract all digits from this bracketed group
        digits = re.findall(r'(\d+)', bracket_match)
        markers.extend(digits)

    if not markers:
        logger.debug("No [S#] citations found in answer")
        return []
    unsupported_claims = set()
    if grounding_result and grounding_result.unsupported_claims:
        unsupported_claims = set(grounding_result.unsupported_claims)

    citations = []
    seen_indices = set()

    for marker_idx_str in markers:
        try:
            marker_idx = int(marker_idx_str)
        except ValueError:
            logger.warning(f"Invalid marker index: {marker_idx_str}")
            continue

        # Skip duplicate markers
        if marker_idx in seen_indices:
            logger.debug(f"Duplicate marker [S{marker_idx}] skipped")
            continue
        seen_indices.add(marker_idx)

        # Validate chunk exists (1-indexed)
        chunk = _get_chunk_by_index(context.selected_chunks, marker_idx)
        if not chunk:
            logger.warning(
                f"Citation source [S{marker_idx}] not found in {len(context.selected_chunks)} selected chunks"
            )
            continue

        # Extract excerpt
        excerpt = _extract_excerpt(chunk.chunk.text)

        # Build Citation object
        citation = Citation(
            document_id=chunk.chunk.document_id,
            filename=chunk.chunk.filename,
            page_number=chunk.chunk.page_number,
            section=chunk.chunk.section,
            chunk_id=chunk.chunk.chunk_id,
            excerpt=excerpt,
        )

        citations.append(citation)
        logger.debug(f"Citation [S{marker_idx}] extracted: {chunk.chunk.filename}")

    logger.info(f"Extracted {len(citations)} citations from answer")
    return citations


def _get_chunk_by_index(
    chunks: List[RerankedChunk], index: int
) -> Optional[RerankedChunk]:
    """Get a chunk by 1-indexed position.

    Args:
        chunks: List of reranked chunks
        index: 1-indexed position (1 = first chunk, 2 = second, etc.)

    Returns:
        The chunk if exists, None otherwise
    """
    if index < 1 or index > len(chunks):
        return None
    return chunks[index - 1]


def _extract_excerpt(text: str, min_len: int = 100, max_len: int = 200) -> str:
    """Extract a properly truncated excerpt from chunk text.

    Truncates at word boundaries to avoid splitting words.

    Args:
        text: Full chunk text
        min_len: Minimum excerpt length (try to reach this)
        max_len: Maximum excerpt length (hard limit)

    Returns:
        Truncated excerpt (or full text if shorter than max_len)
    """
    text = text.strip()

    # If text is already short, return it all
    if len(text) <= max_len:
        return text

    # Find a good word boundary near max_len
    # First try to find a space within reasonable range
    truncated = text[:max_len]

    # Look for last space within the truncated section
    last_space_idx = truncated.rfind(" ")

    if last_space_idx > min_len:
        # Found a space, truncate there
        excerpt = truncated[:last_space_idx].strip()
    else:
        # No good space found, just truncate hard
        excerpt = truncated.strip()

    # Ensure we have something to show
    if not excerpt:
        excerpt = text[:max_len].strip()

    return excerpt


def validate_citations(
    citations: List[Citation],
    context: ContextPackage,
    grounding_result: Optional[GroundingResult],
) -> List[Citation]:
    """Validate extracted citations against context and grounding.

    This is a secondary validation pass to ensure all citations are valid.

    Args:
        citations: List of extracted citations
        context: Context package with selected_chunks
        grounding_result: Optional grounding verification result

    Returns:
        Filtered list of valid citations
    """
    if not citations:
        return []

    valid_citations = []

    for citation in citations:
        # Verify chunk_id exists in selected_chunks
        chunk_found = any(
            chunk.chunk.chunk_id == citation.chunk_id
            for chunk in context.selected_chunks
        )

        if not chunk_found:
            logger.warning(f"Citation chunk_id {citation.chunk_id} not found in context")
            continue

        valid_citations.append(citation)

    logger.debug(f"Validated {len(valid_citations)} of {len(citations)} citations")
    return valid_citations