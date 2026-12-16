"""M3.4 Response Transparency Panel Builder.

Constructs detailed transparency information showing:
  - Retrieved chunks with scores
  - Reranked chunks
  - Selected chunks supplied to generation
  - Cited chunks actually used in answer

This module provides complete visibility into the retrieval and generation
pipeline for user transparency and debugging.
"""
import logging
import re
from typing import Optional

from app.models.responses import ChunkTransparency, TransparencyPanel
from app.models.workflow import RetrievedCandidate, RerankedChunk

logger = logging.getLogger("app.transparency_builder")


def build_transparency_panel(
    retrieved_candidates: list[RetrievedCandidate],
    reranked_chunks: list[RerankedChunk],
    selected_chunks: list[RerankedChunk],
    answer: str,
    citations: list,
    events: list = None,
) -> TransparencyPanel:
    """Build complete transparency panel from retrieval pipeline outputs.

    Args:
        retrieved_candidates: Initial vector search results
        reranked_chunks: Candidates after reranking
        selected_chunks: Chunks supplied to generation
        answer: Generated answer text
        citations: List of Citation objects
        events: Optional list of workflow events with timing data

    Returns:
        TransparencyPanel with detailed chunk information and scores
    """
    # Extract citation markers from answer
    citation_map = _build_citation_map(answer, selected_chunks)
    cited_chunk_ids = set(c.chunk_id for c in citations)

    # Build transparency objects for each stage
    retrieved = [
        _build_chunk_transparency(
            candidate.chunk,
            retrieval_score=candidate.score,
            rerank_score=None,
            was_cited=candidate.chunk.chunk_id in cited_chunk_ids,
            citation_markers=citation_map.get(candidate.chunk.chunk_id, [])
        )
        for candidate in retrieved_candidates
    ]

    reranked = [
        _build_chunk_transparency(
            chunk.chunk,
            retrieval_score=chunk.score,
            rerank_score=chunk.rerank_score,
            was_cited=chunk.chunk.chunk_id in cited_chunk_ids,
            citation_markers=citation_map.get(chunk.chunk.chunk_id, [])
        )
        for chunk in reranked_chunks
    ]

    selected = [
        _build_chunk_transparency(
            chunk.chunk,
            retrieval_score=chunk.score,
            rerank_score=chunk.rerank_score,
            was_cited=chunk.chunk.chunk_id in cited_chunk_ids,
            citation_markers=citation_map.get(chunk.chunk.chunk_id, [])
        )
        for chunk in selected_chunks
    ]

    cited = [
        transparency
        for transparency in selected
        if transparency.was_cited
    ]

    # Extract stage timing from events
    stage_timing = _extract_stage_timing(events or [])

    logger.debug(
        f"Built transparency panel: "
        f"{len(retrieved)} retrieved, "
        f"{len(reranked)} reranked, "
        f"{len(selected)} selected, "
        f"{len(cited)} cited"
    )

    return TransparencyPanel(
        retrieved_chunks=retrieved,
        reranked_chunks=reranked,
        selected_chunks=selected,
        cited_chunks=cited,
        stage_timing=stage_timing,
    )


def _build_chunk_transparency(
    chunk,
    retrieval_score: float,
    rerank_score: Optional[float],
    was_cited: bool,
    citation_markers: list[str],
) -> ChunkTransparency:
    """Build a ChunkTransparency object from a chunk and scores."""
    return ChunkTransparency(
        chunk_id=chunk.chunk_id,
        document_id=chunk.document_id,
        document_name=chunk.filename,
        page_number=chunk.page_number,
        section=chunk.section,
        text=chunk.text,
        retrieval_score=round(retrieval_score, 4),
        rerank_score=round(rerank_score, 4) if rerank_score is not None else None,
        was_cited=was_cited,
        citation_markers=citation_markers,
    )


def _extract_stage_timing(events: list) -> dict:
    """Extract per-stage timing from workflow events.

    Args:
        events: List of WorkflowEvent objects from workflow state

    Returns:
        Dict mapping stage names to latency in milliseconds
    """
    timing = {}
    if not events:
        return timing
    for event in events:
        # Handle both dict and WorkflowEvent objects
        if hasattr(event, 'stage'):
            stage = event.stage
            latency_ms = event.latency_ms
        else:
            stage = event.get('stage')
            latency_ms = event.get('latency_ms')
        if stage and latency_ms is not None:
            timing[stage] = latency_ms
    return timing


def _build_citation_map(answer: str, selected_chunks: list[RerankedChunk]) -> dict[str, list[str]]:
    """Build a map from chunk_id to citation markers (e.g., ['S1', 'S3']).

    Args:
        answer: Generated answer with [S#] markers
        selected_chunks: Selected chunks in order

    Returns:
        Dict mapping chunk_id to list of markers like ['S1', 'S2']
    """
    # Extract all [S#] markers from answer
    bracket_pattern = r'\[S\d+(?:\s*,\s*S\d+)*\]'
    bracket_matches = re.findall(bracket_pattern, answer)

    markers = []
    for bracket_match in bracket_matches:
        digits = re.findall(r'(\d+)', bracket_match)
        markers.extend(digits)

    # Build map from marker index to chunk_id
    citation_map: dict[str, list[str]] = {}
    for marker_idx_str in markers:
        try:
            marker_idx = int(marker_idx_str)
            if 1 <= marker_idx <= len(selected_chunks):
                chunk = selected_chunks[marker_idx - 1]
                chunk_id = chunk.chunk.chunk_id
                if chunk_id not in citation_map:
                    citation_map[chunk_id] = []
                citation_map[chunk_id].append(f"S{marker_idx}")
        except (ValueError, IndexError):
            continue

    return citation_map