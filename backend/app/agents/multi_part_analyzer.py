"""M3.1.2 Multi-Part Query Analyzer.

Identifies and decomposes multi-part queries into individual information requirements.

Features:
  - Identifies single vs multi-part queries
  - Decomposes queries while preserving relationships
  - Analyzes each requirement for clarity and ambiguity
  - Uses conversation history and document context
  - Handles comparative queries as connected requirements
  - Graceful fallback for LLM failures

Design:
  - Reuses existing Gemini infrastructure
  - Structured LLM output with validation
  - Does not guess knowledge base availability
  - Returns meaningful requirements, never empty placeholders
"""

import json
import logging
import re
from typing import Any, Optional

from app.core.config import settings
from app.core.exceptions import GenerationError, MalformedModelResponseError
from app.core.retry import with_retry
from app.storage.clarification_state import ClarificationRequirement

logger = logging.getLogger("app.agents.multi_part_analyzer")

_CLIENT: Optional[Any] = None


def _get_client():
    global _CLIENT
    if _CLIENT is None:
        from google import genai
        _CLIENT = genai.Client(api_key=settings.gemini_api_key)
    return _CLIENT


ANALYSIS_INSTRUCTION = """You are a query analysis expert for a knowledge retrieval system.

Analyze the user's query to determine if it contains one or multiple information requirements.

## Task
1. Identify whether the query is single-part or multi-part.
2. If multi-part, decompose into individual requirements while preserving relationships.
3. For each requirement, analyze:
   - Is the intent clear?
   - Is user context missing (time period, specific item, scope)?
   - Are terms ambiguous?
   - Are references unresolved?
   - Does it depend on another requirement?

## Important Rules
- Comparative queries ("compare X and Y") are MULTI-PART with connected requirements.
- Preserve the comparison relationship between requirements.
- Do NOT guess whether knowledge base evidence exists - only flag unclear intent or missing user context.
- Return meaningful requirements, NEVER empty placeholder lists.
- Conjunctions (and, or, also) may indicate multiple requirements, but analyze the semantic intent.
- "What is X and Y?" asking for definitions = multi-part (two separate items).
- "What is X and how does it work?" = multi-part (definition + mechanism).
- "What is the X and Y policy?" referring to one policy = single-part.
- Use conversation history to resolve pronouns and references.
- Use document context to disambiguate abbreviations and terms.

## Output Format
Return ONLY valid JSON matching this schema:
{
  "is_multi_part": boolean,
  "total_requirements": integer (1 for single-part, >1 for multi-part),
  "requirements": [
    {
      "aspect": "brief label (e.g., time_period, product_line, definition_X)",
      "question": "specific clarification question if needed, null if clear",
      "is_clear": boolean (true if intent is clear and no user context missing),
      "depends_on": null or "aspect name of dependency",
      "analysis": "brief reasoning"
    }
  ]
}
"""


def _parse_analysis_response(text: str, original_query: str) -> dict[str, Any]:
    """Parse and validate the analysis response."""
    # Remove code fences if present
    cleaned = re.sub(r"^```(?:json)?\s*", "", text.strip(), flags=re.MULTILINE)
    cleaned = re.sub(r"\s*```$", "", cleaned.strip())

    try:
        data = json.loads(cleaned)
    except json.JSONDecodeError:
        # Try to find JSON object in the text
        match = re.search(r"\{.*\}", text, re.DOTALL)
        if match:
            try:
                data = json.loads(match.group())
            except json.JSONDecodeError as exc:
                raise MalformedModelResponseError(
                    "Analysis response was not valid JSON."
                ) from exc
        else:
            raise MalformedModelResponseError(
                "Analysis response was not valid JSON."
            )

    # Validate required fields
    if "is_multi_part" not in data:
        raise MalformedModelResponseError("Missing 'is_multi_part' field.")
    if "total_requirements" not in data:
        raise MalformedModelResponseError("Missing 'total_requirements' field.")
    if "requirements" not in data or not isinstance(data["requirements"], list):
        raise MalformedModelResponseError("Missing or invalid 'requirements' field.")

    # Validate consistency
    if data["total_requirements"] != len(data["requirements"]):
        raise MalformedModelResponseError(
            f"total_requirements ({data['total_requirements']}) does not match requirements list length ({len(data['requirements'])})"
        )

    # Validate each requirement
    for i, req in enumerate(data["requirements"]):
        if not isinstance(req, dict):
            raise MalformedModelResponseError(f"Requirement {i} is not a dictionary.")

        required_fields = ["aspect", "question", "is_clear", "depends_on", "analysis"]
        for field in required_fields:
            if field not in req:
                raise MalformedModelResponseError(f"Requirement {i} missing '{field}' field.")

    # Ensure non-empty requirements for valid queries
    if data["total_requirements"] == 0 and original_query.strip():
        raise MalformedModelResponseError("Cannot have zero requirements for a valid query.")

    return data


def convert_to_clarification_requirements(
    analysis: dict[str, Any]
) -> list[ClarificationRequirement]:
    """Convert analysis output to ClarificationRequirement objects.

    Args:
        analysis: Output from analyze_query

    Returns:
        List of ClarificationRequirement objects
    """
    requirements = []

    for req in analysis["requirements"]:
        clarification_req = ClarificationRequirement(
            aspect=req["aspect"],
            question=req["question"] if req["question"] else "",
            resolved=req["is_clear"],  # Clear requirements are already resolved
            response=None
        )
        requirements.append(clarification_req)

    return requirements


def analyze_query(
    query: str,
    conversation_history: Optional[list[dict[str, str]]] = None,
    document_context: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """Analyze query and decompose into information requirements.

    Args:
        query: User's question
        conversation_history: Recent conversation messages
        document_context: Selected document names/metadata

    Returns:
        Dictionary with:
          - is_multi_part: bool
          - total_requirements: int
          - requirements: list of dicts (aspect, question, is_clear, depends_on, analysis)

    Raises:
        GenerationError: If analysis fails
        MalformedModelResponseError: If response cannot be parsed
    """
    if not query or not query.strip():
        raise GenerationError("Query must not be empty.")

    prompt = f"User query: {query}"

    # Add document context
    if document_context and document_context.get('selected_documents'):
        doc_names = document_context.get('selected_documents', [])
        prompt += f"\n\nDocument context: {', '.join(doc_names)}"

    # Add conversation history
    if conversation_history:
        history_text = "\n".join(
            f"{item.get('role', 'user')}: {item.get('content', '')}"
            for item in conversation_history[-8:]
        )
        prompt += f"\n\nHistory:\n{history_text}"

    client = _get_client()
    try:
        response = with_retry(lambda: client.models.generate_content(
            model=settings.gemini_model,
            contents=prompt,
            config={
                "system_instruction": ANALYSIS_INSTRUCTION,
                "temperature": 0.3,
                "max_output_tokens": 2048,
                "response_mime_type": "application/json",
            },
        ))

        text = response.text
        if not text or not text.strip():
            raise MalformedModelResponseError("Analysis response was empty.")

        result = _parse_analysis_response(text, query)
        logger.info(
            f"Query analyzed: multi_part={result['is_multi_part']}, requirements={result['total_requirements']}"
        )
        return result
    except (GenerationError, MalformedModelResponseError):
        raise
    except Exception as exc:
        logger.error(f"Multi-part analysis failed: {exc}")
        raise GenerationError("Multi-part query analysis failed.") from exc