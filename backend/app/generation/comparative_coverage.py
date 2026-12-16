"""Comparative query coverage assessment.

This module validates that comparative queries have evidence for BOTH comparison items.

Design:
  - Extracts comparison items from the original query using LLM structured output
  - Validates which retrieved chunks provide evidence for each item
  - Returns coverage status: both_covered, item_a_only, item_b_only, neither, or unidentifiable
  - Confidence calculation uses coverage result to avoid false-HIGH scenarios

Correctness:
  - References actual chunk IDs (validated against selected_chunks)
  - Fails closed: unidentifiable items or unverifiable coverage → LOW confidence
  - Does not accept fabricated chunk IDs
"""

import json
import logging
import re
from typing import List, Optional, Set

from pydantic import BaseModel, Field

from app.core.config import settings
from app.core.exceptions import MalformedModelResponseError
from app.core.retry import with_retry
from app.models.workflow import ContextPackage

logger = logging.getLogger("app.comparative_coverage")

_CLIENT: Optional[any] = None


def _get_client():
    global _CLIENT
    if _CLIENT is None:
        from google import genai
        _CLIENT = genai.Client(api_key=settings.gemini_api_key)
    return _CLIENT


class ComparisonItems(BaseModel):
    """Extracted comparison items from query."""

    item_a: str = Field(..., description="First item/concept being compared")
    item_b: str = Field(..., description="Second item/concept being compared")
    identifiable: bool = Field(..., description="Whether both items could be clearly identified")


class ChunkCoverage(BaseModel):
    """Coverage assessment for a single chunk."""

    chunk_id: str = Field(..., description="The chunk ID being assessed")
    covers_item_a: bool = Field(..., description="Whether this chunk provides evidence for item A")
    covers_item_b: bool = Field(..., description="Whether this chunk provides evidence for item B")


class CoverageResult(BaseModel):
    """Complete coverage assessment result."""

    items: Optional[ComparisonItems] = None
    item_a_chunks: Set[str] = Field(default_factory=set)
    item_b_chunks: Set[str] = Field(default_factory=set)
    status: str = Field(
        default="unidentifiable",
        description="both_covered | item_a_only | item_b_only | neither | unidentifiable"
    )


ITEM_EXTRACTION_INSTRUCTION = """You are a comparison item extractor.

Given a comparative query, identify the two items/concepts being compared.

Return ONLY a JSON object with this exact shape:

{
  "item_a": "First item name",
  "item_b": "Second item name",
  "identifiable": true
}

If the query does not contain two clearly identifiable comparison items, set "identifiable": false and use placeholder values.

Examples:
- "Compare vacation leave and sick leave" → {"item_a": "vacation leave", "item_b": "sick leave", "identifiable": true}
- "What's the difference between Policy A and Policy B?" → {"item_a": "Policy A", "item_b": "Policy B", "identifiable": true}
- "Which is better?" → {"item_a": "unknown", "item_b": "unknown", "identifiable": false}

Return ONLY the JSON, no other text.
"""


COVERAGE_ASSESSMENT_INSTRUCTION = """You are a coverage assessor for comparative queries.

You will be given:
1. Two comparison items (item_a and item_b)
2. Multiple text chunks with chunk IDs

For each chunk, determine:
- Does it contain information about item_a?
- Does it contain information about item_b?
- A chunk can cover both, one, or neither item

Return ONLY a JSON array with this exact shape:

[
  {"chunk_id": "chunk1", "covers_item_a": true, "covers_item_b": false},
  {"chunk_id": "chunk2", "covers_item_a": false, "covers_item_b": true},
  ...
]

Rules:
- Use the exact chunk_id provided
- Be conservative: only mark as true if chunk clearly discusses that item
- General context without specific mention does not count as coverage
- Return ONLY the JSON array, no other text
"""


def _extract_comparison_items(query: str) -> ComparisonItems:
    """Extract the two items being compared from the query.

    Args:
        query: Original comparative query

    Returns:
        ComparisonItems with item_a, item_b, and identifiable flag
    """
    prompt = f"Query: {query}\n\nExtract the two comparison items."
    client = _get_client()

    try:
        response = with_retry(lambda: client.models.generate_content(
            model=settings.gemini_model,
            contents=prompt,
            config={
                "system_instruction": ITEM_EXTRACTION_INSTRUCTION,
                "temperature": 0.0,
                "max_output_tokens": 512,
                "response_mime_type": "application/json",
            },
        ))

        text = response.text
        if not text or not text.strip():
            raise MalformedModelResponseError("Item extraction returned empty response.")

        # Parse JSON
        cleaned = re.sub(r"^```(?:json)?\s*", "", text.strip(), flags=re.MULTILINE)
        cleaned = re.sub(r"\s*```$", "", cleaned.strip())
        data = json.loads(cleaned)

        return ComparisonItems(**data)

    except Exception as exc:
        logger.warning(f"Item extraction failed: {exc}")
        return ComparisonItems(
            item_a="unknown",
            item_b="unknown",
            identifiable=False
        )


def _assess_chunk_coverage(
    items: ComparisonItems,
    context: ContextPackage,
) -> List[ChunkCoverage]:
    """Assess which chunks cover which comparison items.

    Args:
        items: Extracted comparison items
        context: Context package with selected chunks

    Returns:
        List of ChunkCoverage assessments
    """
    if not context.selected_chunks:
        return []

    # Build prompt with chunks
    chunk_texts = []
    for chunk in context.selected_chunks:
        chunk_texts.append(
            f"chunk_id: {chunk.chunk.chunk_id}\n"
            f"text: {chunk.chunk.text[:500]}"  # Limit to 500 chars per chunk
        )

    chunks_str = "\n\n---\n\n".join(chunk_texts)

    prompt = (
        f"Item A: {items.item_a}\n"
        f"Item B: {items.item_b}\n\n"
        f"Chunks:\n{chunks_str}\n\n"
        f"For each chunk, determine coverage of items A and B."
    )

    client = _get_client()

    try:
        response = with_retry(lambda: client.models.generate_content(
            model=settings.gemini_model,
            contents=prompt,
            config={
                "system_instruction": COVERAGE_ASSESSMENT_INSTRUCTION,
                "temperature": 0.0,
                "max_output_tokens": 2048,
                "response_mime_type": "application/json",
            },
        ))

        text = response.text
        if not text or not text.strip():
            raise MalformedModelResponseError("Coverage assessment returned empty response.")

        # Parse JSON
        cleaned = re.sub(r"^```(?:json)?\s*", "", text.strip(), flags=re.MULTILINE)
        cleaned = re.sub(r"\s*```$", "", cleaned.strip())
        data = json.loads(cleaned)

        # Validate chunk IDs against actual chunks
        valid_chunk_ids = {chunk.chunk.chunk_id for chunk in context.selected_chunks}
        validated_coverage = []

        for item in data:
            chunk_id = item.get("chunk_id", "")
            if chunk_id in valid_chunk_ids:
                validated_coverage.append(ChunkCoverage(**item))
            else:
                logger.warning(f"Coverage assessment referenced nonexistent chunk_id: {chunk_id}")

        return validated_coverage

    except Exception as exc:
        logger.warning(f"Coverage assessment failed: {exc}")
        return []


def assess_comparative_coverage(
    query: str,
    context: ContextPackage,
) -> CoverageResult:
    """Assess whether both comparison items have evidence coverage.

    Args:
        query: Original comparative query
        context: Context package with selected chunks

    Returns:
        CoverageResult with status indicating coverage

    Status values:
        - both_covered: Evidence exists for both items
        - item_a_only: Evidence only for first item
        - item_b_only: Evidence only for second item
        - neither: No clear evidence for either item
        - unidentifiable: Could not identify comparison items
    """
    # Extract comparison items
    items = _extract_comparison_items(query)

    if not items.identifiable:
        logger.debug(f"Comparative coverage: items not identifiable → unidentifiable")
        return CoverageResult(
            items=items,
            status="unidentifiable"
        )

    # Assess chunk coverage
    coverage = _assess_chunk_coverage(items, context)

    if not coverage:
        logger.debug(f"Comparative coverage: no coverage assessment → neither")
        return CoverageResult(
            items=items,
            status="neither"
        )

    # Aggregate coverage
    item_a_chunks = {c.chunk_id for c in coverage if c.covers_item_a}
    item_b_chunks = {c.chunk_id for c in coverage if c.covers_item_b}

    # Determine status
    has_a = len(item_a_chunks) > 0
    has_b = len(item_b_chunks) > 0

    if has_a and has_b:
        status = "both_covered"
    elif has_a:
        status = "item_a_only"
    elif has_b:
        status = "item_b_only"
    else:
        status = "neither"

    logger.info(
        f"Comparative coverage: {items.item_a} vs {items.item_b} → "
        f"item_a_chunks={len(item_a_chunks)}, item_b_chunks={len(item_b_chunks)}, status={status}"
    )

    return CoverageResult(
        items=items,
        item_a_chunks=item_a_chunks,
        item_b_chunks=item_b_chunks,
        status=status
    )