"""Query classification service using Gemini."""

import json
import logging
import re
from typing import Any, Optional

from app.core.config import settings
from app.core.exceptions import GenerationError, MalformedModelResponseError
from app.core.retry import with_retry
from app.models.query_understanding import QueryClassification

logger = logging.getLogger("app.query_classifier")

_CLIENT: Optional[Any] = None


def _get_client():
    global _CLIENT
    if _CLIENT is None:
        from google import genai
        _CLIENT = genai.Client(api_key=settings.gemini_api_key)
    return _CLIENT


CLASSIFICATION_INSTRUCTION = """You are a query classification expert for a knowledge retrieval system.

Analyze the user's query and classify it into exactly one of these categories:

1. **Factual**: Requests specific facts, values, definitions, or explanations.
   Examples: "What is remote work policy?", "How many vacation days?", "Define PTO."

2. **Procedural**: Requests steps, instructions, or methods to perform a task.
   Examples: "How do I request time off?", "What are the steps to reset my password?", "Walk me through the approval process."
   Note: Not all "how" questions are procedural. Distinguish between "how to do X" (procedural) and "how does X work?" (factual).

3. **Comparative**: Explicitly requests comparison between two or more items, processes, or policies.
   Examples: "What is the difference between vacation and sick leave?", "Compare the two policies.", "Which option is better?"

4. **Ambiguous**: Insufficient information exists to identify the intended topic, reference, or action.
   Examples: "What about that?", "Tell me more.", "How does that work?" (without prior context), "Can you help?"

   Special handling for abbreviations:
   - If document titles or conversation context clearly establish the meaning of an abbreviation, treat the query as the established meaning
   - Only mark as ambiguous if the abbreviation has multiple plausible meanings AND context does not disambiguate
   - Example: "What is IRS?" with document "Information Retrieval Systems.pdf" selected → factual query about that document
   - Example: "What is IRS?" without relevant context → potentially ambiguous (IRS could be tax agency or other acronym)

Do NOT answer the question — only classify it.
Do NOT classify based on grammar alone — analyze the actual intent.

For ambiguous queries, generate a brief clarifying question that helps identify the intended topic.

Return ONLY a JSON object with this exact shape:
{
  "query_type": "factual" | "procedural" | "comparative" | "ambiguous",
  "confidence": 0.0 to 1.0,
  "routing": "retrieval" or "clarification" (must be "clarification" for ambiguous),
  "clarification_required": boolean (true only for ambiguous),
  "reason": "explanation of classification",
  "clarification_question": "question if ambiguous, null otherwise"
}
"""


def _parse_classification_response(text: str) -> QueryClassification:
    """Parse and validate the model's JSON response."""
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
                    "Classification response was not valid JSON."
                ) from exc
        else:
            raise MalformedModelResponseError(
                "Classification response was not valid JSON."
            )

    # Validate using Pydantic
    try:
        return QueryClassification(**data)
    except Exception as exc:
        raise MalformedModelResponseError(
            f"Classification response validation failed: {str(exc)}"
        ) from exc


def classify_query(
    query: str,
    conversation_history: Optional[list[dict[str, str]]] = None,
    document_context: Optional[dict[str, Any]] = None,
) -> QueryClassification:
    """Classify a query into factual, procedural, comparative, or ambiguous.

    Args:
        query: The user's question to classify.
        conversation_history: Optional recent conversation messages for context.
        document_context: Optional selected document names/metadata for disambiguation.

    Returns:
        QueryClassification with type, confidence, routing, and optional clarification.

    Raises:
        GenerationError: If classification fails.
        MalformedModelResponseError: If the model response cannot be parsed.
    """
    if not query or not query.strip():
        raise GenerationError("Query must not be empty.")

    prompt = f"User query: {query}"

    # Add document context for disambiguation (e.g., 'IRS' could mean tax forms OR Information Retrieval Systems)
    if document_context and document_context.get('selected_documents'):
        doc_names = document_context.get('selected_documents', [])
        prompt += f"\n\nSelected knowledge base documents: {', '.join(doc_names)}"
        prompt += "\nConsider document titles when disambiguating abbreviations and terms."

    if conversation_history:
        # Include recent history to help resolve references
        history_text = "\n".join(
            f"{item.get('role', 'user')}: {item.get('content', '')}"
            for item in conversation_history[-8:]
        )
        prompt += f"\n\nRecent conversation context:\n{history_text}"

    client = _get_client()
    try:
        response = with_retry(lambda: client.models.generate_content(
            model=settings.gemini_model,
            contents=prompt,
            config={
                "system_instruction": CLASSIFICATION_INSTRUCTION,
                "temperature": 0.3,
                "max_output_tokens": 2048,
                "response_mime_type": "application/json",
            },
        ))

        text = response.text
        if not text or not text.strip():
            raise MalformedModelResponseError("Classification response was empty.")

        result = _parse_classification_response(text)
        logger.info(
            f"Query classified",
            extra={
                "query_type": result.query_type,
                "confidence": result.confidence,
                "routing": result.routing,
            }
        )
        return result
    except (GenerationError, MalformedModelResponseError):
        raise
    except Exception as exc:
        raise GenerationError("Query classification failed.") from exc