"""Abstention response detector - identifies when an answer indicates insufficient evidence.

This module detects patterns in generated answers that indicate the system could not
find sufficient information to answer the question, even if the grounding checker
technically validates the statement as "supported".
"""

import re
from typing import Optional


def is_abstention_response(answer: str) -> bool:
    """Detect if an answer indicates insufficient evidence or abstention.

    This checks for common patterns where the model correctly states that
    information is unavailable, which should be treated as an abstention
    rather than a supported answer.

    Args:
        answer: The generated answer text

    Returns:
        True if the answer indicates insufficient evidence, False otherwise
    """
    if not answer or not answer.strip():
        return True

    answer_lower = answer.lower()

    # Check for "no specific X policy" pattern at the start of the answer
    # This indicates the exact requested information is not available
    if re.search(r"no specific [a-z0-9\- ]+ policy", answer_lower):
        return True

    # Explicit statements about lack of information
    abstention_patterns = [
        r"does not contain (any|enough|sufficient) information",
        r"no information (about|regarding|on)",
        r"not (mentioned|found|available|provided) in the (context|documents|evidence)",
        r"the (context|documents|evidence) (does not|do not) (contain|have|provide)",
        r"insufficient (context|evidence|information)",
        r"insufficient to (answer|provide)",
        r"unable to (answer|provide|find)",
        r"there is no (mention|information|reference)",
        r"the provided (context|documents|evidence) do not contain",
        r"i don't have (enough|sufficient) information",
        r"i cannot (answer|provide) from the (context|documents|evidence)",
    ]

    for pattern in abstention_patterns:
        if re.search(pattern, answer_lower):
            return True

    # Check if the answer is very short and suggests missing info
    if len(answer.strip()) < 100:
        short_patterns = [
            r"no information",
            r"not found",
            r"not available",
            r"not mentioned",
        ]
        for pattern in short_patterns:
            if re.search(pattern, answer_lower):
                return True

    return False


def get_abstention_reason(answer: str) -> Optional[str]:
    """Extract the reason for abstention from the answer.

    Args:
        answer: The generated answer text

    Returns:
        The extracted reason, or None if not an abstention response
    """
    if not is_abstention_response(answer):
        return None

    # Extract the explanation part of the answer
    answer_lower = answer.lower()

    # Common patterns for reasons
    if "not mentioned" in answer_lower:
        return "The requested information is not mentioned in the provided documents."
    elif "no information" in answer_lower:
        return "No information about the requested topic was found in the provided documents."
    elif "insufficient" in answer_lower:
        return "The provided documents contain insufficient information to answer this question."
    elif "does not contain" in answer_lower:
        return "The provided documents do not contain information relevant to this question."
    else:
        return "The provided documents do not contain sufficient information to answer this question."