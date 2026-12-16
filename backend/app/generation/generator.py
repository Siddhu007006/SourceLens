"""Grounded answer generation using the Google Gen AI SDK.

The system instruction enforces:
  - use only the retrieved context
  - do not invent unsupported facts
  - distinguish evidence from inference
  - acknowledge missing information
  - provide source references
  - answer the user's original question clearly

Query-type-specific instructions tailor formatting for factual, procedural,
and comparative queries to improve answer quality and structure.
"""

import json
import logging
from typing import Any, List, Optional


from app.core.config import settings
from app.core.exceptions import (
    GenerationError,
    MalformedModelResponseError,
    ProviderError,
    ProviderRateLimitError,
    ProviderTimeoutError,
)
from app.core.retry import with_retry
from app.models.workflow import ContextPackage, RerankedChunk

logger = logging.getLogger("app.generator")

_CLIENT: Optional[Any] = None


def _get_client():
    global _CLIENT
    if _CLIENT is None:
        from google import genai
        _CLIENT = genai.Client(api_key=settings.gemini_api_key)
    return _CLIENT


SYSTEM_INSTRUCTION = """You are a grounded retrieval-augmented generation assistant.

Rules:
1. Answer the user's ORIGINAL question clearly and concisely.
2. Use ONLY the provided retrieved context. Do not use outside knowledge.
3. Do not invent or fabricate facts that are not supported by the context.
4. If the context does not contain enough information to answer, say so explicitly.
5. For partial evidence: answer what IS supported, identify what is missing, cite only supporting sources.
6. Distinguish between facts directly stated in the evidence and reasonable inferences.
7. Reference sources using the bracketed source IDs provided (e.g. [S1], [S2]).
8. If multiple sources support a claim, cite all relevant source IDs.
9. Keep the answer focused and directly responsive to the question.
"""

FACTUAL_INSTRUCTION = """You are a grounded retrieval-augmented generation assistant specialized in providing factual answers.

Rules:
1. Answer the user's ORIGINAL question with specific facts, definitions, or values.
2. Use ONLY the provided retrieved context. Do not use outside knowledge.
3. Do not invent or fabricate facts that are not supported by the context.
4. If the context does not contain enough information to answer, say so explicitly.
5. For partial evidence: provide supported facts, identify missing information, cite only supporting sources.
6. Present facts concisely and directly, without unnecessary elaboration.
7. Reference sources using the bracketed source IDs provided (e.g. [S1], [S2]).
8. If multiple sources support a fact, cite all relevant source IDs.
9. Focus on accuracy and precision over completeness.
"""

PROCEDURAL_INSTRUCTION = """You are a grounded retrieval-augmented generation assistant specialized in providing step-by-step instructions.

Rules:
1. Answer the user's ORIGINAL question by providing clear, numbered steps.
2. Use ONLY the provided retrieved context. Do not use outside knowledge.
3. Do not invent or fabricate steps that are not supported by the context.
4. If the context does not contain enough information to answer, say so explicitly.
5. For partial evidence: provide supported steps, identify missing steps, cite only supporting sources.
6. Present steps in logical, sequential order with clear transitions between steps.
7. Use numbered lists (1., 2., 3., ...) for step clarity.
8. For each step, reference the source using bracketed source IDs (e.g. [S1]).
9. Highlight important notes, prerequisites, or warnings.
10. Keep language imperative and action-oriented.
"""

COMPARATIVE_INSTRUCTION = """You are a grounded retrieval-augmented generation assistant specialized in providing comparative analysis.

Rules:
1. Answer the user's ORIGINAL question by clearly comparing the specified items or processes.
2. Use ONLY the provided retrieved context. Do not use outside knowledge.
3. Do not invent or fabricate facts that are not supported by the context.
4. If the context does not contain enough information to answer, say so explicitly.
5. For partial evidence: compare what is supported, identify missing information, cite only supporting sources.
6. Organize comparisons using clear structure (e.g., "Item A: ...", "Item B: ...", "Key Differences: ...").
7. Highlight similarities and differences explicitly.
8. For each comparison point, reference relevant sources using bracketed source IDs (e.g. [S1], [S2]).
9. If you cannot find information for one item, state that explicitly.
10. Be objective and avoid unsupported value judgments.
"""


def _get_system_instruction(query_type: Optional[str]) -> str:
    """Get the appropriate system instruction based on query type.

    Args:
        query_type: One of "factual", "procedural", "comparative", or None for default

    Returns:
        The appropriate system instruction string
    """
    if query_type == "factual":
        return FACTUAL_INSTRUCTION
    elif query_type == "procedural":
        return PROCEDURAL_INSTRUCTION
    elif query_type == "comparative":
        return COMPARATIVE_INSTRUCTION
    else:
        # Default for None, "ambiguous", or unknown types
        return SYSTEM_INSTRUCTION


def _build_context_text(chunks: List[RerankedChunk]) -> str:
    parts: List[str] = []
    for i, item in enumerate(chunks, 1):
        source_id = f"S{i}"
        meta_parts = [f"source_id={source_id}"]
        meta_parts.append(f"document={item.chunk.filename}")
        if item.chunk.page_number is not None:
            meta_parts.append(f"page={item.chunk.page_number}")
        if item.chunk.section:
            meta_parts.append(f"section={item.chunk.section}")
        meta_parts.append(f"chunk_id={item.chunk.chunk_id}")
        header = " | ".join(meta_parts)
        parts.append(f"[{header}]\n{item.chunk.text}")
    return "\n\n---\n\n".join(parts)


def _build_prompt(context: ContextPackage) -> str:
    context_text = _build_context_text(context.selected_chunks)
    return (
        f"User's original question: {context.question}\n\n"
        f"Retrieved evidence:\n{context_text}\n\n"
        f"Answer the user's original question using ONLY the evidence above. "
        f"Cite sources using [S1], [S2], etc. "
        f"If the evidence is insufficient, state that clearly."
    )


def generate_answer(context: ContextPackage, query_type: Optional[str] = None) -> str:
    """Generate a grounded answer from the context package.

    Args:
        context: The context package containing question and selected chunks
        query_type: Optional query type to select appropriate system instruction

    Returns:
        Generated answer text

    Raises:
        GenerationError: If generation fails
        ProviderError: If provider returns an error
        ProviderRateLimitError: If rate limit is hit
        ProviderTimeoutError: If request times out
    """
    if not context.selected_chunks:
        return (
            "I don't have enough information from the provided documents to answer "
            "this question."
        )

    system_instruction = _get_system_instruction(query_type)
    prompt = _build_prompt(context)
    client = _get_client()
    try:
        response = with_retry(lambda: client.models.generate_content(
            model=settings.gemini_model,
            contents=prompt,
            config={
                "system_instruction": system_instruction,
                "temperature": 0.2,
                "max_output_tokens": 4096,
            },
        ))
        text = response.text
        if not text or not text.strip():
            raise MalformedModelResponseError("The model returned an empty response.")
        return text.strip()
    except (
        GenerationError,
        MalformedModelResponseError,
        ProviderError,
        ProviderRateLimitError,
        ProviderTimeoutError,
    ):
        raise
    except Exception as exc:
        logger.error(
            "Answer generation failed: %s: %s",
            type(exc).__name__,
            exc,
        )
        msg = str(exc).lower()
        if "timeout" in msg or "deadline" in msg:
            raise ProviderTimeoutError("Generation request timed out.") from exc
        if "rate" in msg and "limit" in msg:
            raise ProviderRateLimitError("Generation rate limit reached.") from exc
        raise GenerationError("Answer generation failed.") from exc