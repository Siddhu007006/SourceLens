"""M3.1.3 Clarification Integration Tests.

Tests for enhanced ClarificationAgent with multi-part analyzer integration:
  - Clear single-part and multi-part queries
  - Targeted questions for unresolved requirements only
  - Preservation of resolved requirements
  - Context resolution (history and documents)
  - Backward compatibility with legacy interface
  - Provider failure handling
"""
import pytest
from unittest.mock import MagicMock, patch

from app.agents.clarification import ClarificationAgent, ClarificationDecision
from app.storage.clarification_state import ClarificationRequirement


class TestClearQueries:
    """Test clear queries requiring no clarification."""

    def test_clear_factual_query(self):
        """Clear factual query requires no clarification."""
        agent = ClarificationAgent()

        analysis = {
            "is_multi_part": False,
            "total_requirements": 1,
            "requirements": [
                {
                    "aspect": "annual_leave_policy",
                    "question": None,
                    "is_clear": True,
                    "depends_on": None,
                    "analysis": "Clear factual query"
                }
            ]
        }

        decision = agent.analyze_with_multi_part(
            "What is the annual leave policy?",
            [],
            None,
            analysis
        )

        assert decision.clarification_required is False
        assert decision.reason == "All information requirements are clear and can be processed."
        assert len(decision.requirements) == 1
        assert decision.requirements[0].resolved is True
        assert len(decision.resolved_requirements) == 1
        assert len(decision.unresolved_requirements) == 0
        assert decision.clarification_question is None

    def test_clear_procedural_query(self):
        """Clear procedural query requires no clarification."""
        agent = ClarificationAgent()

        analysis = {
            "is_multi_part": False,
            "total_requirements": 1,
            "requirements": [
                {
                    "aspect": "password_reset_procedure",
                    "question": None,
                    "is_clear": True,
                    "depends_on": None,
                    "analysis": "Clear procedural query"
                }
            ]
        }

        decision = agent.analyze_with_multi_part(
            "How do I reset my password?",
            [],
            None,
            analysis
        )

        assert decision.clarification_required is False
        assert len(decision.unresolved_requirements) == 0

    def test_clear_comparative_query(self):
        """Clear comparative query requires no clarification."""
        agent = ClarificationAgent()

        analysis = {
            "is_multi_part": True,
            "total_requirements": 2,
            "requirements": [
                {
                    "aspect": "python_comparison",
                    "question": None,
                    "is_clear": True,
                    "depends_on": None,
                    "analysis": "First item clear"
                },
                {
                    "aspect": "java_comparison",
                    "question": None,
                    "is_clear": True,
                    "depends_on": "python_comparison",
                    "analysis": "Second item clear"
                }
            ]
        }

        decision = agent.analyze_with_multi_part(
            "Compare Python and Java",
            [],
            None,
            analysis
        )

        assert decision.clarification_required is False
        assert decision.is_multi_part is True
        assert len(decision.resolved_requirements) == 2
        assert len(decision.unresolved_requirements) == 0


class TestMultiPartQueries:
    """Test multi-part query handling."""

    def test_clear_multi_part_no_clarification(self):
        """Clear multi-part query with all resolved requirements."""
        agent = ClarificationAgent()

        analysis = {
            "is_multi_part": True,
            "total_requirements": 2,
            "requirements": [
                {
                    "aspect": "definition_python",
                    "question": None,
                    "is_clear": True,
                    "depends_on": None,
                    "analysis": "Clear"
                },
                {
                    "aspect": "definition_java",
                    "question": None,
                    "is_clear": True,
                    "depends_on": None,
                    "analysis": "Clear"
                }
            ]
        }

        decision = agent.analyze_with_multi_part(
            "What is Python and Java?",
            [],
            None,
            analysis
        )

        assert decision.clarification_required is False
        assert decision.is_multi_part is True
        assert len(decision.resolved_requirements) == 2

    def test_one_unresolved_requirement(self):
        """Multi-part query with one unresolved requirement."""
        agent = ClarificationAgent()

        analysis = {
            "is_multi_part": True,
            "total_requirements": 2,
            "requirements": [
                {
                    "aspect": "time_period",
                    "question": "Which fiscal year?",
                    "is_clear": False,
                    "depends_on": None,
                    "analysis": "Time ambiguous"
                },
                {
                    "aspect": "sales_query",
                    "question": None,
                    "is_clear": True,
                    "depends_on": None,
                    "analysis": "Clear"
                }
            ]
        }

        decision = agent.analyze_with_multi_part(
            "What were the sales last year?",
            [],
            None,
            analysis
        )

        assert decision.clarification_required is True
        assert decision.is_multi_part is True
        assert len(decision.resolved_requirements) == 1
        assert len(decision.unresolved_requirements) == 1
        assert decision.unresolved_requirements[0].aspect == "time_period"
        assert decision.clarification_question == "Which fiscal year?"
        assert "1 unresolved requirement(s) and 1 resolved requirement(s)" in decision.reason

    def test_multiple_unresolved_requirements(self):
        """Multi-part query with multiple unresolved requirements."""
        agent = ClarificationAgent()

        analysis = {
            "is_multi_part": True,
            "total_requirements": 3,
            "requirements": [
                {
                    "aspect": "time_period",
                    "question": "Which time period?",
                    "is_clear": False,
                    "depends_on": None,
                    "analysis": "Ambiguous"
                },
                {
                    "aspect": "product_line",
                    "question": "Which product line?",
                    "is_clear": False,
                    "depends_on": None,
                    "analysis": "Ambiguous"
                },
                {
                    "aspect": "region",
                    "question": "Which region?",
                    "is_clear": False,
                    "depends_on": None,
                    "analysis": "Ambiguous"
                }
            ]
        }

        decision = agent.analyze_with_multi_part(
            "What were the sales?",
            [],
            None,
            analysis
        )

        assert decision.clarification_required is True
        assert len(decision.unresolved_requirements) == 3
        assert len(decision.resolved_requirements) == 0
        assert "Which time period?" in decision.clarification_question
        assert "Which product line?" in decision.clarification_question
        assert "Which region?" in decision.clarification_question


class TestTargetedQuestions:
    """Test targeted clarification question generation."""

    def test_single_unresolved_targeted_question(self):
        """Single unresolved requirement generates targeted question."""
        agent = ClarificationAgent()

        analysis = {
            "is_multi_part": False,
            "total_requirements": 1,
            "requirements": [
                {
                    "aspect": "time_period",
                    "question": "Which fiscal year do you mean?",
                    "is_clear": False,
                    "depends_on": None,
                    "analysis": "Ambiguous"
                }
            ]
        }

        decision = agent.analyze_with_multi_part(
            "What were the sales?",
            [],
            None,
            analysis
        )

        assert decision.clarification_required is True
        assert decision.clarification_question == "Which fiscal year do you mean?"

    def test_multiple_unresolved_combined_question(self):
        """Multiple unresolved requirements combine into one question."""
        agent = ClarificationAgent()

        analysis = {
            "is_multi_part": True,
            "total_requirements": 2,
            "requirements": [
                {
                    "aspect": "time_period",
                    "question": "Which year?",
                    "is_clear": False,
                    "depends_on": None,
                    "analysis": "Ambiguous"
                },
                {
                    "aspect": "scope",
                    "question": "Which department?",
                    "is_clear": False,
                    "depends_on": None,
                    "analysis": "Ambiguous"
                }
            ]
        }

        decision = agent.analyze_with_multi_part(
            "What were the sales?",
            [],
            None,
            analysis
        )

        assert decision.clarification_required is True
        # Both questions present
        assert "Which year?" in decision.clarification_question
        assert "Which department?" in decision.clarification_question

    def test_question_includes_document_context(self):
        """Clarification question includes document context when available."""
        agent = ClarificationAgent()

        analysis = {
            "is_multi_part": False,
            "total_requirements": 1,
            "requirements": [
                {
                    "aspect": "scope",
                    "question": "Which region?",
                    "is_clear": False,
                    "depends_on": None,
                    "analysis": "Ambiguous"
                }
            ]
        }

        doc_context = {"selected_documents": ["Sales Report 2023.pdf", "Regional Data.xlsx"]}

        decision = agent.analyze_with_multi_part(
            "What were the sales?",
            [],
            doc_context,
            analysis
        )

        assert decision.clarification_required is True
        assert "Which region?" in decision.clarification_question
        assert "Sales Report 2023.pdf" in decision.clarification_question
        assert "Regional Data.xlsx" in decision.clarification_question


class TestContextResolution:
    """Test resolution via conversation history and document context."""

    def test_reference_resolved_by_history(self):
        """Pronoun reference resolved by conversation history."""
        agent = ClarificationAgent()

        analysis = {
            "is_multi_part": False,
            "total_requirements": 1,
            "requirements": [
                {
                    "aspect": "sick_leave_reference",
                    "question": None,
                    "is_clear": True,
                    "depends_on": None,
                    "analysis": "Reference resolved by history"
                }
            ]
        }

        history = [
            {"role": "user", "content": "What are the leave policies?"},
            {"role": "assistant", "content": "Annual leave and sick leave."}
        ]

        decision = agent.analyze_with_multi_part(
            "What about the second one?",
            history,
            None,
            analysis
        )

        assert decision.clarification_required is False
        assert decision.requirements[0].resolved is True

    def test_abbreviation_resolved_by_document_context(self):
        """Abbreviation disambiguated by document context."""
        agent = ClarificationAgent()

        analysis = {
            "is_multi_part": False,
            "total_requirements": 1,
            "requirements": [
                {
                    "aspect": "irs_definition",
                    "question": None,
                    "is_clear": True,
                    "depends_on": None,
                    "analysis": "IRS refers to Information Retrieval Systems from document"
                }
            ]
        }

        doc_context = {"selected_documents": ["Information Retrieval Systems.pdf"]}

        decision = agent.analyze_with_multi_part(
            "What is IRS?",
            [],
            doc_context,
            analysis
        )

        assert decision.clarification_required is False
        assert decision.requirements[0].resolved is True


class TestIncompleteComparisons:
    """Test incomplete comparison handling."""

    def test_incomplete_comparison_requires_clarification(self):
        """Incomplete comparison requires clarification."""
        agent = ClarificationAgent()

        analysis = {
            "is_multi_part": True,
            "total_requirements": 2,
            "requirements": [
                {
                    "aspect": "python_comparison",
                    "question": None,
                    "is_clear": True,
                    "depends_on": None,
                    "analysis": "First item clear"
                },
                {
                    "aspect": "second_item_comparison",
                    "question": "What is the second item you want to compare?",
                    "is_clear": False,
                    "depends_on": "python_comparison",
                    "analysis": "Second item missing"
                }
            ]
        }

        decision = agent.analyze_with_multi_part(
            "Compare Python and",
            [],
            None,
            analysis
        )

        assert decision.clarification_required is True
        assert len(decision.unresolved_requirements) == 1
        assert "second item" in decision.clarification_question.lower()


class TestKnowledgeBaseAvailability:
    """Test distinction between ambiguous intent and unavailable evidence."""

    def test_clear_intent_with_potentially_unavailable_evidence(self):
        """Clear intent marked as clear even if evidence may not exist."""
        agent = ClarificationAgent()

        analysis = {
            "is_multi_part": False,
            "total_requirements": 1,
            "requirements": [
                {
                    "aspect": "unicorn_policy",
                    "question": None,
                    "is_clear": True,
                    "depends_on": None,
                    "analysis": "Intent clear - evidence availability determined during retrieval"
                }
            ]
        }

        decision = agent.analyze_with_multi_part(
            "What is the unicorn policy?",
            [],
            None,
            analysis
        )

        # Clear intent, no clarification needed (evidence availability is retrieval's concern)
        assert decision.clarification_required is False
        assert decision.requirements[0].resolved is True


class TestRequirementPreservation:
    """Test preservation of resolved requirements."""

    def test_resolved_requirements_preserved(self):
        """Resolved requirements are preserved in decision."""
        agent = ClarificationAgent()

        analysis = {
            "is_multi_part": True,
            "total_requirements": 3,
            "requirements": [
                {
                    "aspect": "query_type",
                    "question": None,
                    "is_clear": True,
                    "depends_on": None,
                    "analysis": "Clear"
                },
                {
                    "aspect": "time_period",
                    "question": "Which time period?",
                    "is_clear": False,
                    "depends_on": None,
                    "analysis": "Ambiguous"
                },
                {
                    "aspect": "metric",
                    "question": None,
                    "is_clear": True,
                    "depends_on": None,
                    "analysis": "Clear"
                }
            ]
        }

        decision = agent.analyze_with_multi_part(
            "What were the sales?",
            [],
            None,
            analysis
        )

        assert decision.clarification_required is True
        assert len(decision.resolved_requirements) == 2
        assert len(decision.unresolved_requirements) == 1
        # Resolved requirements preserved
        resolved_aspects = [r.aspect for r in decision.resolved_requirements]
        assert "query_type" in resolved_aspects
        assert "metric" in resolved_aspects
        # Only unresolved in clarification
        assert decision.unresolved_requirements[0].aspect == "time_period"


class TestFallbackPatternAnalysis:
    """Test fallback to pattern-based analysis when multi-part analyzer unavailable."""

    def test_fallback_generic_query(self):
        """Fallback detects generic queries."""
        agent = ClarificationAgent()

        # No analysis provided, fallback to patterns
        decision = agent.analyze_with_multi_part(
            "tell me more",
            [],
            None,
            None  # No analysis
        )

        assert decision.clarification_required is True
        assert decision.is_multi_part is False
        assert len(decision.unresolved_requirements) == 1
        assert decision.unresolved_requirements[0].aspect == "generic_query"

    def test_fallback_unresolved_reference(self):
        """Fallback detects unresolved references."""
        agent = ClarificationAgent()

        decision = agent.analyze_with_multi_part(
            "What is it?",
            [],
            None,
            None
        )

        assert decision.clarification_required is True
        assert decision.unresolved_requirements[0].aspect == "unresolved_reference"
        assert "reference" in decision.clarification_question.lower()

    def test_fallback_clear_query(self):
        """Fallback allows clear queries."""
        agent = ClarificationAgent()

        decision = agent.analyze_with_multi_part(
            "What is the annual leave policy?",
            [],
            None,
            None
        )

        assert decision.clarification_required is False
        assert len(decision.unresolved_requirements) == 0


class TestBackwardCompatibility:
    """Test backward compatibility with legacy analyze() interface."""

    def test_legacy_analyze_clear_query(self):
        """Legacy analyze() interface works for clear queries."""
        agent = ClarificationAgent()

        needs_clarification, question = agent.analyze(
            "What is the annual leave policy?",
            []
        )

        assert needs_clarification is False
        assert question is None

    def test_legacy_analyze_ambiguous_query(self):
        """Legacy analyze() interface works for ambiguous queries."""
        agent = ClarificationAgent()

        needs_clarification, question = agent.analyze(
            "tell me more",
            []
        )

        assert needs_clarification is True
        assert question is not None
        assert "specify" in question.lower()

    def test_legacy_analyze_with_history(self):
        """Legacy analyze() uses history for reference resolution."""
        agent = ClarificationAgent()

        history = [
            {"role": "user", "content": "What are the policies?"},
            {"role": "assistant", "content": "Leave and remote work."}
        ]

        needs_clarification, question = agent.analyze(
            "Tell me about the first one",
            history
        )

        # History resolves reference
        assert needs_clarification is False


class TestActionVerbBypassRemoval:
    """Test that action verb bypass is removed as required."""

    def test_short_pronoun_query_requires_clarification(self):
        """Short pronoun queries require clarification (action verb bypass removed)."""
        agent = ClarificationAgent()

        # Short queries with pronouns should require clarification
        needs_clarification, question = agent.analyze(
            "What is it?",
            []
        )

        assert needs_clarification is True
        assert "reference" in question.lower()

    def test_pronoun_queries_require_clarification(self):
        """Pronoun queries require clarification without history."""
        agent = ClarificationAgent()

        for query in ["Tell me about it", "Show me that", "What about those"]:
            needs_clarification, question = agent.analyze(query, [])
            assert needs_clarification is True


class TestErrorHandling:
    """Test provider failure and invalid analysis handling."""

    def test_empty_analysis_uses_fallback(self):
        """Empty analysis dict uses fallback patterns."""
        agent = ClarificationAgent()

        decision = agent.analyze_with_multi_part(
            "What is the policy?",
            [],
            None,
            {}  # Empty analysis
        )

        # Fallback should handle this
        assert decision is not None
        assert isinstance(decision, ClarificationDecision)

    def test_malformed_analysis_uses_fallback(self):
        """Malformed analysis uses fallback patterns."""
        agent = ClarificationAgent()

        malformed = {
            "is_multi_part": True,
            # Missing requirements
        }

        decision = agent.analyze_with_multi_part(
            "What is the policy?",
            [],
            None,
            malformed
        )

        # Should not crash, uses empty requirements list
        assert decision is not None
        assert len(decision.requirements) == 0