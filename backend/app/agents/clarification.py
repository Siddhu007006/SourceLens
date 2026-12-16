"""M3.1 Clarification Agent - Detects ambiguous, incomplete, and multi-part queries.

This agent determines when user queries require clarification before proceeding
with retrieval and generation. It detects:
  - Unresolved pronoun references (without conversation history)
  - Vague or ambiguous terminology
  - Incomplete requests missing essential context
  - Multi-part queries requiring decomposition

Design:
  - Minimal false positives: only blocks genuinely ambiguous queries
  - Leverages conversation history to resolve follow-up questions
  - Generates targeted clarification questions
  - Prevents unnecessary clarification loops

M3.1.3 Enhancements:
  - Integrates multi-part query analyzer
  - Generates targeted questions for unresolved requirements only
  - Preserves resolved requirements
  - Structured clarification decisions
  - Compatible with ClarificationState persistence
"""
import logging
import re
from dataclasses import dataclass, field
from typing import Any, Optional

from app.core.exceptions import GenerationError, MalformedModelResponseError
from app.storage.clarification_state import ClarificationRequirement

logger = logging.getLogger("app.agents.clarification")


@dataclass
class ClarificationDecision:
    """Structured clarification decision with multi-part support."""
    clarification_required: bool
    reason: str
    requirements: list[ClarificationRequirement] = field(default_factory=list)
    resolved_requirements: list[ClarificationRequirement] = field(default_factory=list)
    unresolved_requirements: list[ClarificationRequirement] = field(default_factory=list)
    clarification_question: Optional[str] = None
    original_query: str = ""
    is_multi_part: bool = False


class ClarificationAgent:
    """Detect queries requiring clarification before retrieval."""

    # Vague queries without meaningful content
    _GENERIC = re.compile(
        r"^(why|how|what about (it|that|this)|explain (it|that|this)|tell me more|show me|give me)[?.! ]*$",
        re.I
    )

    # Unresolved pronoun references
    _UNRESOLVED_REFERENCE = re.compile(
        r"\b(it|they|them)\b|\b(that|this|those|these)\s*(?:[?.!,]|$)|\b(that|this)\s+(one|thing)\b",
        re.I,
    )

    # Incomplete comparative queries
    _INCOMPLETE_COMPARISON = re.compile(
        r"\b(compare|difference|versus|vs\.?|better|worse)\b.*\b(and|or)\s*$",
        re.I
    )

    # Questions with missing context
    _MISSING_CONTEXT_PATTERNS = [
        re.compile(r"^what (is|are) (the|a|an)\s*$", re.I),  # "What is the"
        re.compile(r"^(how (do|does|can|should|to)|when|where|who)\s*$", re.I),  # "How do"
        re.compile(r"^(tell|show|explain|describe)\s+(me\s+)?(about\s+)?$", re.I),  # "Tell me about"
    ]

    def analyze_with_multi_part(
        self,
        question: str,
        history: list[dict[str, str]],
        document_context: Optional[dict] = None,
        analysis_result: Optional[dict[str, Any]] = None
    ) -> ClarificationDecision:
        """Analyze query with multi-part decomposition support.

        Args:
            question: User's query string
            history: Recent conversation history (role, content pairs)
            document_context: Optional document selection context
            analysis_result: Optional pre-computed multi-part analysis

        Returns:
            ClarificationDecision with requirements and targeted questions
        """
        normalized = " ".join(question.split())

        # If analysis provided, use it; otherwise fall back to regex patterns
        if analysis_result:
            return self._process_multi_part_analysis(
                question, normalized, analysis_result, history, document_context
            )

        # Fallback to legacy pattern-based analysis
        return self._fallback_pattern_analysis(
            question, normalized, history, document_context
        )

    def _process_multi_part_analysis(
        self,
        original_query: str,
        normalized: str,
        analysis: dict[str, Any],
        history: list[dict[str, str]],
        document_context: Optional[dict]
    ) -> ClarificationDecision:
        """Process multi-part analysis results into clarification decision.

        Args:
            original_query: Original user query
            normalized: Normalized query string
            analysis: Multi-part analysis result
            history: Conversation history
            document_context: Document context

        Returns:
            ClarificationDecision
        """
        is_multi_part = analysis.get("is_multi_part", False)
        requirements_data = analysis.get("requirements", [])

        # Convert to ClarificationRequirement objects
        requirements = []
        resolved = []
        unresolved = []

        for req_data in requirements_data:
            req = ClarificationRequirement(
                aspect=req_data["aspect"],
                question=req_data.get("question") or "",
                resolved=req_data.get("is_clear", False),
                response=None
            )
            requirements.append(req)

            if req.resolved:
                resolved.append(req)
            else:
                unresolved.append(req)

        # Determine if clarification is needed
        clarification_required = len(unresolved) > 0

        if not clarification_required:
            # All requirements clear
            return ClarificationDecision(
                clarification_required=False,
                reason="All information requirements are clear and can be processed.",
                requirements=requirements,
                resolved_requirements=resolved,
                unresolved_requirements=[],
                clarification_question=None,
                original_query=original_query,
                is_multi_part=is_multi_part
            )

        # Generate targeted question for unresolved requirements
        clarification_question = self._generate_targeted_question(
            unresolved, original_query, document_context
        )

        reason = self._generate_reason(is_multi_part, len(unresolved), len(resolved))

        return ClarificationDecision(
            clarification_required=True,
            reason=reason,
            requirements=requirements,
            resolved_requirements=resolved,
            unresolved_requirements=unresolved,
            clarification_question=clarification_question,
            original_query=original_query,
            is_multi_part=is_multi_part
        )

    def _fallback_pattern_analysis(
        self,
        original_query: str,
        normalized: str,
        history: list[dict[str, str]],
        document_context: Optional[dict]
    ) -> ClarificationDecision:
        """Fallback pattern-based analysis when multi-part analyzer unavailable.

        Args:
            original_query: Original user query
            normalized: Normalized query string
            history: Conversation history
            document_context: Document context

        Returns:
            ClarificationDecision
        """
        # Use legacy analyze method
        needs_clarification, question = self.analyze(original_query, history, document_context)

        if not needs_clarification:
            return ClarificationDecision(
                clarification_required=False,
                reason="Query is sufficiently specific based on pattern analysis.",
                requirements=[],
                resolved_requirements=[],
                unresolved_requirements=[],
                clarification_question=None,
                original_query=original_query,
                is_multi_part=False
            )

        # Create single unresolved requirement
        reason_type = self._detect_pattern_type(normalized, history)
        requirement = ClarificationRequirement(
            aspect=reason_type,
            question=question or "",
            resolved=False,
            response=None
        )

        return ClarificationDecision(
            clarification_required=True,
            reason=f"Query requires clarification: {reason_type}",
            requirements=[requirement],
            resolved_requirements=[],
            unresolved_requirements=[requirement],
            clarification_question=question,
            original_query=original_query,
            is_multi_part=False
        )

    def _detect_pattern_type(self, normalized: str, history: list[dict[str, str]]) -> str:
        """Detect which pattern triggered clarification."""
        if self._is_generic(normalized):
            return "generic_query"
        if not history and self._has_unresolved_reference(normalized):
            return "unresolved_reference"
        if self._is_incomplete_comparison(normalized):
            return "incomplete_comparison"
        if self._has_missing_context(normalized):
            return "missing_context"
        return "ambiguous_query"

    def _generate_targeted_question(
        self,
        unresolved: list[ClarificationRequirement],
        original_query: str,
        document_context: Optional[dict]
    ) -> str:
        """Generate targeted follow-up question for unresolved requirements.

        Args:
            unresolved: List of unresolved requirements
            original_query: Original user query
            document_context: Document context

        Returns:
            Clarification question string
        """
        if not unresolved:
            return ""

        if len(unresolved) == 1:
            # Single unresolved requirement
            req = unresolved[0]
            question = req.question if req.question else f"Could you clarify the {req.aspect}?"
        else:
            # Multiple unresolved requirements
            questions = []
            for req in unresolved:
                q = req.question if req.question else f"What is the {req.aspect}?"
                questions.append(q)
            question = " Additionally, ".join(questions)

        # Enhance with document context if available
        if document_context and document_context.get("selected_documents"):
            doc_names = document_context["selected_documents"]
            doc_list = ", ".join(doc_names)
            question += f" (You have selected: {doc_list})"

        return question

    def _generate_reason(self, is_multi_part: bool, unresolved_count: int, resolved_count: int) -> str:
        """Generate human-readable reason for clarification decision."""
        if is_multi_part:
            if resolved_count > 0:
                return f"Multi-part query with {unresolved_count} unresolved requirement(s) and {resolved_count} resolved requirement(s)."
            else:
                return f"Multi-part query with {unresolved_count} unresolved requirement(s)."
        else:
            return f"Query has {unresolved_count} unresolved information requirement(s)."

    def analyze(
        self,
        question: str,
        history: list[dict[str, str]],
        document_context: Optional[dict] = None
    ) -> tuple[bool, str | None]:
        """Legacy interface: Analyze whether a query requires clarification.

        Args:
            question: User's query string
            history: Recent conversation history (role, content pairs)
            document_context: Optional document selection context

        Returns:
            (needs_clarification, clarification_question) tuple
        """
        normalized = " ".join(question.split())

        # If we have conversation history, resolve references first
        if history:
            # Check if question references previous conversation
            if self._references_history(normalized, history):
                # History provides context, no clarification needed
                logger.debug("Query references conversation history, allowing resolution")
                return False, None

        # Check for vague generic queries
        if self._is_generic(normalized):
            logger.info(f"Generic query detected: {normalized[:50]}")
            return True, self._generate_clarification("generic", normalized, document_context)

        # Check for unresolved pronoun references (only without history)
        if not history and self._has_unresolved_reference(normalized):
            logger.info(f"Unresolved reference detected: {normalized[:50]}")
            return True, self._generate_clarification("reference", normalized, document_context)

        # Check for incomplete comparisons
        if self._is_incomplete_comparison(normalized):
            logger.info(f"Incomplete comparison detected: {normalized[:50]}")
            return True, self._generate_clarification("incomplete_comparison", normalized, document_context)

        # Check for missing context patterns
        if self._has_missing_context(normalized):
            logger.info(f"Missing context detected: {normalized[:50]}")
            return True, self._generate_clarification("missing_context", normalized, document_context)

        # Query is sufficiently specific
        logger.debug("Query is sufficiently specified, no clarification required")
        return False, None

    def _is_generic(self, question: str) -> bool:
        """Check if query is too vague to process."""
        return bool(self._GENERIC.fullmatch(question))

    def _has_unresolved_reference(self, question: str) -> bool:
        """Check for pronoun references without antecedent."""
        if not self._UNRESOLVED_REFERENCE.search(question):
            return False

        words = re.findall(r"[\w']+", question)
        normalized = question.lower()

        # Check if the query has substantive content beyond the pronoun
        # Remove pronouns and check if meaningful content remains
        pronouns = {'it', 'they', 'them', 'that', 'this', 'those', 'these', 'its'}
        content_words = [w for w in words if w.lower() not in pronouns and len(w) > 2]

        # If very short (<=4 content words) with pronouns, likely needs clarification
        if len(content_words) <= 4:
            return True

        # If longer but pronoun appears at start or end without clear antecedent
        # Example: "What is that policy?" -> "that" is vague
        if normalized.startswith(('what is that', 'what is this', 'what about that', 'what about this')):
            return True

        # If query is mostly about the pronoun reference without context
        pronoun_count = sum(1 for w in words if w.lower() in pronouns)
        if pronoun_count > 0 and len(content_words) <= 6:
            return True

        return False

    def _is_incomplete_comparison(self, question: str) -> bool:
        """Check for comparative queries missing second item."""
        return bool(self._INCOMPLETE_COMPARISON.search(question))

    def _has_missing_context(self, question: str) -> bool:
        """Check for questions ending prematurely or with incomplete phrases."""
        words = question.strip().split()
        normalized = question.lower()

        # Check for very short queries (1-3 words)
        if len(words) <= 3:
            for pattern in self._MISSING_CONTEXT_PATTERNS:
                if pattern.search(question):
                    return True

        # Check for incomplete phrases ending with prepositions or determiners
        incomplete_endings = [
            r'\b(for|to|from|with|about|in|on|at|by|of)\s*$',
            r'\b(the|a|an|that|this|these|those)\s*$',
            r'\b(policy|plan|process|procedure|rule|guideline)\s*for\s*$',
        ]

        for pattern in incomplete_endings:
            if re.search(pattern, normalized):
                return True

        # Check for questions that start with "what is/are" but have minimal content
        if re.match(r'^(what is|what are|what do|what does)\s+[a-z]{1,4}\s*$', normalized):
            return True

        return False

    def _references_history(self, question: str, history: list[dict[str, str]]) -> bool:
        """Check if question references recent conversation.

        Returns True if question appears to build on previous conversation,
        allowing resolution using history context.
        """
        if not history:
            return False

        normalized = question.lower()

        # Look for follow-up patterns
        followup_patterns = [
            r"\b(also|additionally|furthermore|moreover)\b",
            r"\b(related|similar|same)\s+(document|topic|question)\b",
            r"\bfollow.?up\b",
            r"\b(continue|back to)\b",
            r"\b(earlier|previous|before)\b",
        ]

        for pattern in followup_patterns:
            if re.search(pattern, question, re.I):
                logger.debug(f"Follow-up pattern detected: {pattern}")
                return True

        # Check for pronouns that might reference history
        # Only allow if history contains relevant content
        if self._has_unresolved_reference(question):
            # Check if recent history has substantive content
            recent_content = " ".join([msg.get("content", "") for msg in history[-4:]])
            # If history has minimal content (< 20 chars), don't allow reference resolution
            # Reduced threshold from 50 to 20 to allow valid short antecedents like "Explain the VPN setup."
            if len(recent_content.strip()) < 20:
                logger.debug("History present but content too minimal for reference resolution")
                return False
            # Otherwise, allow pronoun resolution with history
            logger.debug("Pronoun reference with substantive history, allowing resolution")
            return True

        # Check for entity/topic overlap with history
        # Extract entities from question
        question_words = set(re.findall(r'\b\w{4,}\b', normalized))
        if not question_words:
            return False

        # Check if any query entities appear in recent history
        for msg in history[-4:]:
            msg_content = msg.get("content", "").lower()
            msg_words = set(re.findall(r'\b\w{4,}\b', msg_content))
            overlap = question_words & msg_words
            if overlap:
                logger.debug(f"Entity overlap with history: {overlap}")
                return True

        # No clear reference to history
        logger.debug("History present but no clear reference detected")
        return False

    def _generate_clarification(
        self,
        reason_type: str,
        question: str,
        document_context: Optional[dict] = None
    ) -> str:
        """Generate targeted clarification question based on detected issue."""

        clarifications = {
            "generic": (
                "Your question is too general. Could you please specify what document, "
                "topic, or information you're looking for?"
            ),
            "reference": (
                "Your question contains a reference (like 'it', 'that', or 'this') that I cannot resolve. "
                "Could you please specify which document, topic, or item you're referring to?"
            ),
            "incomplete_comparison": (
                "Your question appears to be comparing items, but it's incomplete. "
                "Could you please specify all items you want to compare?"
            ),
            "missing_context": (
                "Your question seems incomplete. Could you please provide more details "
                "about what specifically you'd like to know?"
            ),
        }

        base_clarification = clarifications.get(
            reason_type,
            "Could you please provide more context or rephrase your question?"
        )

        # Enhance with document context if available
        if document_context and document_context.get("selected_documents"):
            doc_names = document_context["selected_documents"]
            doc_list = ", ".join(doc_names)
            base_clarification += f" You have selected: {doc_list}"

        return base_clarification