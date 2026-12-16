"""Evidence sufficiency evaluator - checks if retrieved evidence answers the question.

This module provides pre-generation evaluation of whether the retrieved context
contains sufficient information to answer the user's specific question.

This is distinct from post-generation grounding validation, which checks whether
the generated answer is supported by evidence. Evidence sufficiency checks whether
evidence exists BEFORE generation to decide if we should generate or abstain.
"""

import logging
from typing import Optional

from app.core.config import settings
from app.core.exceptions import SufficiencyCheckError
from app.core.retry import with_retry
from app.models.workflow import ContextPackage, SufficiencyResult

logger = logging.getLogger("app.sufficiency")


_CLIENT: Optional = None


def _get_client():
    global _CLIENT
    if _CLIENT is None:
        from google import genai
        _CLIENT = genai.Client(api_key=settings.gemini_api_key)
    return _CLIENT


SUFFICIENCY_INSTRUCTION = """You are an evidence sufficiency evaluator.

Given a user's question and retrieved evidence chunks, determine whether the evidence
contains sufficient information to answer the question.

Return ONLY a JSON object with this exact shape:
{
  "sufficiency": "sufficient" | "partial" | "insufficient",
  "supported_requirements": ["requirement 1", ...],
  "unsupported_requirements": ["requirement 2", ...],
  "reasoning": "explanation"
}

Rules:
- "sufficient": All requested information is present in the evidence.
- "partial": Some requested information is present, but some is missing.
- "insufficient": The evidence does not contain the requested information.
- Do not consider general knowledge; only the provided evidence matters.
- For partial sufficiency, list which requirements are supported and which are missing.
- For partial answers, the system should answer the supported parts and acknowledge missing parts.
- Return ONLY the JSON, no other text.
"""


def _build_sufficiency_prompt(context: ContextPackage) -> str:
    """Build the prompt for evidence sufficiency evaluation."""
    evidence_parts = []
    for i, item in enumerate(context.selected_chunks, 1):
        evidence_parts.append(f"[S{i}] {item.chunk.text}")
    evidence = "\n\n".join(evidence_parts)

    return (
        f"User's question: {context.question}\n\n"
        f"Retrieved evidence:\n{evidence}\n\n"
        f"Evaluate whether the evidence contains sufficient information to answer the question."
    )


def _parse_sufficiency_response(text: str) -> SufficiencyResult:
    """Parse the LLM response into a SufficiencyResult."""
    import re
    import json

    # Strip markdown code fences if present
    cleaned = re.sub(r"^```(?:json)?\s*", "", text.strip(), flags=re.MULTILINE)
    cleaned = re.sub(r"\s*```$", "", cleaned.strip())

    try:
        data = json.loads(cleaned)
    except json.JSONDecodeError:
        # Try to find a JSON object in the text
        match = re.search(r"\{.*\}", text, re.DOTALL)
        if match:
            try:
                data = json.loads(match.group())
            except json.JSONDecodeError:
                raise SufficiencyCheckError("Sufficiency response was not valid JSON.")
        else:
            raise SufficiencyCheckError("Sufficiency response was not valid JSON.")

    sufficiency = data.get("sufficiency", "insufficient")
    if sufficiency not in ("sufficient", "partial", "insufficient"):
        sufficiency = "insufficient"

    return SufficiencyResult(
        sufficiency=sufficiency,
        supported_requirements=data.get("supported_requirements", []),
        unsupported_requirements=data.get("unsupported_requirements", []),
        reasoning=data.get("reasoning", ""),
    )


def check_evidence_sufficiency(context: ContextPackage) -> SufficiencyResult:
    """Evaluate whether the retrieved evidence is sufficient to answer the question.

    Args:
        context: The context package containing question and selected chunks

    Returns:
        SufficiencyResult with sufficiency status and requirement breakdown

    Raises:
        SufficiencyCheckError: If the check fails
    """
    if not context.selected_chunks:
        return SufficiencyResult(
            sufficiency="insufficient",
            supported_requirements=[],
            unsupported_requirements=[context.question],
            reasoning="No evidence was retrieved.",
        )

    prompt = _build_sufficiency_prompt(context)
    client = _get_client()

    try:
        response = with_retry(lambda: client.models.generate_content(
            model=settings.gemini_model,
            contents=prompt,
            config={
                "system_instruction": SUFFICIENCY_INSTRUCTION,
                "temperature": 0.0,
                "max_output_tokens": 1024,
                "response_mime_type": "application/json",
            },
        ))
        text = response.text
        if not text or not text.strip():
            raise SufficiencyCheckError("Sufficiency response was empty.")

        return _parse_sufficiency_response(text)

    except SufficiencyCheckError:
        raise
    except Exception as exc:
        logger.error(f"Evidence sufficiency check failed: {exc}")
        # Fail-closed: treat as insufficient if check fails
        return SufficiencyResult(
            sufficiency="insufficient",
            supported_requirements=[],
            unsupported_requirements=[context.question],
            reasoning=f"Sufficiency check failed: {str(exc)}",
        )