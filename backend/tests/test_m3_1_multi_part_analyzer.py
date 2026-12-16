"""M3.1.2 Multi-Part Query Analysis Tests.

Comprehensive test coverage for multi-part query decomposition:
  - Single factual, procedural, comparative queries
  - Multi-part queries with clear and ambiguous requirements
  - Context-dependent follow-up questions
  - Comparison preservation
  - Dependency tracking
  - Invalid LLM output handling
  - Provider failure handling

Uses deterministic mocked responses for reliable automated testing.
"""
import json
import pytest
from unittest.mock import MagicMock, patch

from app.agents.multi_part_analyzer import (
    analyze_query,
    convert_to_clarification_requirements,
    _parse_analysis_response,
)
from app.core.exceptions import GenerationError, MalformedModelResponseError
from app.storage.clarification_state import ClarificationRequirement


class TestSinglePartQueries:
    """Test single information requirement queries."""

    @patch('app.agents.multi_part_analyzer._get_client')
    def test_single_factual_query(self, mock_get_client):
        """Single factual query returns one clear requirement."""
        mock_response = MagicMock()
        mock_response.text = json.dumps({
            "is_multi_part": False,
            "total_requirements": 1,
            "requirements": [
                {
                    "aspect": "annual_leave_policy",
                    "question": None,
                    "is_clear": True,
                    "depends_on": None,
                    "analysis": "Single clear factual query"
                }
            ]
        })

        mock_client = MagicMock()
        mock_client.models.generate_content.return_value = mock_response
        mock_get_client.return_value = mock_client

        result = analyze_query("What is the annual leave policy?")

        assert result["is_multi_part"] is False
        assert result["total_requirements"] == 1
        assert len(result["requirements"]) == 1
        assert result["requirements"][0]["aspect"] == "annual_leave_policy"
        assert result["requirements"][0]["is_clear"] is True
        assert result["requirements"][0]["question"] is None

    @patch('app.agents.multi_part_analyzer._get_client')
    def test_single_procedural_query(self, mock_get_client):
        """Single procedural query returns one clear requirement."""
        mock_response = MagicMock()
        mock_response.text = json.dumps({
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
        })

        mock_client = MagicMock()
        mock_client.models.generate_content.return_value = mock_response
        mock_get_client.return_value = mock_client

        result = analyze_query("How do I reset my password?")

        assert result["is_multi_part"] is False
        assert result["total_requirements"] == 1
        assert result["requirements"][0]["is_clear"] is True


class TestComparativeQueries:
    """Test comparative query handling."""

    @patch('app.agents.multi_part_analyzer._get_client')
    def test_complete_comparative_query(self, mock_get_client):
        """Complete comparison returns two connected requirements."""
        mock_response = MagicMock()
        mock_response.text = json.dumps({
            "is_multi_part": True,
            "total_requirements": 2,
            "requirements": [
                {
                    "aspect": "python_comparison",
                    "question": None,
                    "is_clear": True,
                    "depends_on": None,
                    "analysis": "First item in comparison"
                },
                {
                    "aspect": "java_comparison",
                    "question": None,
                    "is_clear": True,
                    "depends_on": "python_comparison",
                    "analysis": "Second item in comparison, connected to first"
                }
            ]
        })

        mock_client = MagicMock()
        mock_client.models.generate_content.return_value = mock_response
        mock_get_client.return_value = mock_client

        result = analyze_query("Compare Python and Java")

        assert result["is_multi_part"] is True
        assert result["total_requirements"] == 2
        assert result["requirements"][0]["aspect"] == "python_comparison"
        assert result["requirements"][1]["aspect"] == "java_comparison"
        assert result["requirements"][1]["depends_on"] == "python_comparison"

    @patch('app.agents.multi_part_analyzer._get_client')
    def test_incomplete_comparative_query(self, mock_get_client):
        """Incomplete comparison flags missing second item."""
        mock_response = MagicMock()
        mock_response.text = json.dumps({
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
                    "analysis": "Second comparison item missing"
                }
            ]
        })

        mock_client = MagicMock()
        mock_client.models.generate_content.return_value = mock_response
        mock_get_client.return_value = mock_client

        result = analyze_query("Compare Python and")

        assert result["is_multi_part"] is True
        assert result["total_requirements"] == 2
        assert result["requirements"][1]["is_clear"] is False
        assert result["requirements"][1]["question"] is not None


class TestMultiPartQueries:
    """Test multi-part query decomposition."""

    @patch('app.agents.multi_part_analyzer._get_client')
    def test_multiple_clear_requirements(self, mock_get_client):
        """Multi-part query with all clear requirements."""
        mock_response = MagicMock()
        mock_response.text = json.dumps({
            "is_multi_part": True,
            "total_requirements": 2,
            "requirements": [
                {
                    "aspect": "definition_python",
                    "question": None,
                    "is_clear": True,
                    "depends_on": None,
                    "analysis": "Clear definition request for Python"
                },
                {
                    "aspect": "definition_java",
                    "question": None,
                    "is_clear": True,
                    "depends_on": None,
                    "analysis": "Clear definition request for Java"
                }
            ]
        })

        mock_client = MagicMock()
        mock_client.models.generate_content.return_value = mock_response
        mock_get_client.return_value = mock_client

        result = analyze_query("What is Python and Java?")

        assert result["is_multi_part"] is True
        assert result["total_requirements"] == 2
        assert all(req["is_clear"] for req in result["requirements"])

    @patch('app.agents.multi_part_analyzer._get_client')
    def test_one_ambiguous_requirement(self, mock_get_client):
        """Multi-part query with one ambiguous requirement."""
        mock_response = MagicMock()
        mock_response.text = json.dumps({
            "is_multi_part": True,
            "total_requirements": 2,
            "requirements": [
                {
                    "aspect": "time_period",
                    "question": "Which fiscal year?",
                    "is_clear": False,
                    "depends_on": None,
                    "analysis": "Time reference ambiguous"
                },
                {
                    "aspect": "sales_query",
                    "question": None,
                    "is_clear": True,
                    "depends_on": None,
                    "analysis": "Sales metric request is clear"
                }
            ]
        })

        mock_client = MagicMock()
        mock_client.models.generate_content.return_value = mock_response
        mock_get_client.return_value = mock_client

        result = analyze_query("What were the sales last year?")

        assert result["is_multi_part"] is True
        assert result["total_requirements"] == 2
        assert not result["requirements"][0]["is_clear"]
        assert result["requirements"][0]["question"] is not None
        assert result["requirements"][1]["is_clear"]

    @patch('app.agents.multi_part_analyzer._get_client')
    def test_multiple_ambiguous_requirements(self, mock_get_client):
        """Multi-part query with multiple ambiguous requirements."""
        mock_response = MagicMock()
        mock_response.text = json.dumps({
            "is_multi_part": True,
            "total_requirements": 3,
            "requirements": [
                {
                    "aspect": "time_period",
                    "question": "Which time period?",
                    "is_clear": False,
                    "depends_on": None,
                    "analysis": "Time not specified"
                },
                {
                    "aspect": "product_line",
                    "question": "Which product line?",
                    "is_clear": False,
                    "depends_on": None,
                    "analysis": "Product scope not specified"
                },
                {
                    "aspect": "region",
                    "question": "Which region?",
                    "is_clear": False,
                    "depends_on": None,
                    "analysis": "Geographic scope not specified"
                }
            ]
        })

        mock_client = MagicMock()
        mock_client.models.generate_content.return_value = mock_response
        mock_get_client.return_value = mock_client

        result = analyze_query("What were the sales?")

        assert result["is_multi_part"] is True
        assert result["total_requirements"] == 3
        assert all(not req["is_clear"] for req in result["requirements"])
        assert all(req["question"] is not None for req in result["requirements"])


class TestContextDependentQueries:
    """Test queries with conversation history and document context."""

    @patch('app.agents.multi_part_analyzer._get_client')
    def test_reference_resolved_by_history(self, mock_get_client):
        """Follow-up question resolved by conversation history."""
        mock_response = MagicMock()
        mock_response.text = json.dumps({
            "is_multi_part": False,
            "total_requirements": 1,
            "requirements": [
                {
                    "aspect": "sick_leave_reference",
                    "question": None,
                    "is_clear": True,
                    "depends_on": None,
                    "analysis": "Reference resolved by history - 'second one' is sick leave"
                }
            ]
        })

        mock_client = MagicMock()
        mock_client.models.generate_content.return_value = mock_response
        mock_get_client.return_value = mock_client

        history = [
            {"role": "user", "content": "What are the leave policies?"},
            {"role": "assistant", "content": "Annual leave and sick leave."}
        ]

        result = analyze_query("What about the second one?", conversation_history=history)

        assert result["is_multi_part"] is False
        assert result["requirements"][0]["is_clear"] is True

        # Verify history was passed to LLM
        call_args = mock_client.models.generate_content.call_args
        assert "History:" in call_args[1]["contents"]

    @patch('app.agents.multi_part_analyzer._get_client')
    def test_abbreviation_resolved_by_document_context(self, mock_get_client):
        """Abbreviation disambiguated by document context."""
        mock_response = MagicMock()
        mock_response.text = json.dumps({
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
        })

        mock_client = MagicMock()
        mock_client.models.generate_content.return_value = mock_response
        mock_get_client.return_value = mock_client

        doc_context = {"selected_documents": ["Information Retrieval Systems.pdf"]}

        result = analyze_query("What is IRS?", document_context=doc_context)

        assert result["is_multi_part"] is False
        assert result["requirements"][0]["is_clear"] is True

        # Verify document context was passed
        call_args = mock_client.models.generate_content.call_args
        assert "Document context:" in call_args[1]["contents"]


class TestConjunctionHandling:
    """Test queries with conjunctions that may or may not be multi-part."""

    @patch('app.agents.multi_part_analyzer._get_client')
    def test_conjunction_single_requirement(self, mock_get_client):
        """Query with conjunction but single information requirement."""
        mock_response = MagicMock()
        mock_response.text = json.dumps({
            "is_multi_part": False,
            "total_requirements": 1,
            "requirements": [
                {
                    "aspect": "vacation_and_sick_leave_policy",
                    "question": None,
                    "is_clear": True,
                    "depends_on": None,
                    "analysis": "Single policy covering both vacation and sick leave"
                }
            ]
        })

        mock_client = MagicMock()
        mock_client.models.generate_content.return_value = mock_response
        mock_get_client.return_value = mock_client

        result = analyze_query("What is the vacation and sick leave policy?")

        assert result["is_multi_part"] is False
        assert result["total_requirements"] == 1


class TestDependencyTracking:
    """Test requirement dependencies."""

    @patch('app.agents.multi_part_analyzer._get_client')
    def test_requirements_with_dependencies(self, mock_get_client):
        """Multi-part query with dependencies between requirements."""
        mock_response = MagicMock()
        mock_response.text = json.dumps({
            "is_multi_part": True,
            "total_requirements": 2,
            "requirements": [
                {
                    "aspect": "python_definition",
                    "question": None,
                    "is_clear": True,
                    "depends_on": None,
                    "analysis": "Primary requirement"
                },
                {
                    "aspect": "python_usage",
                    "question": None,
                    "is_clear": True,
                    "depends_on": "python_definition",
                    "analysis": "Depends on understanding Python first"
                }
            ]
        })

        mock_client = MagicMock()
        mock_client.models.generate_content.return_value = mock_response
        mock_get_client.return_value = mock_client

        result = analyze_query("What is Python and how is it used?")

        assert result["is_multi_part"] is True
        assert result["requirements"][1]["depends_on"] == "python_definition"


class TestKnowledgeBaseAvailability:
    """Test that analyzer does not guess knowledge base evidence availability."""

    @patch('app.agents.multi_part_analyzer._get_client')
    def test_clear_query_with_potentially_unavailable_evidence(self, mock_get_client):
        """Clear query marked as clear even if evidence may not exist."""
        mock_response = MagicMock()
        mock_response.text = json.dumps({
            "is_multi_part": False,
            "total_requirements": 1,
            "requirements": [
                {
                    "aspect": "unicorn_policy",
                    "question": None,
                    "is_clear": True,
                    "depends_on": None,
                    "analysis": "Intent is clear - whether evidence exists is determined during retrieval"
                }
            ]
        })

        mock_client = MagicMock()
        mock_client.models.generate_content.return_value = mock_response
        mock_get_client.return_value = mock_client

        result = analyze_query("What is the unicorn policy?")

        # Clear intent, even though 'unicorn policy' likely doesn't exist
        assert result["requirements"][0]["is_clear"] is True
        assert result["requirements"][0]["question"] is None


class TestErrorHandling:
    """Test invalid LLM output and provider failures."""

    def test_invalid_json_raises_error(self):
        """Invalid JSON raises MalformedModelResponseError."""
        with pytest.raises(MalformedModelResponseError, match="not valid JSON"):
            _parse_analysis_response("This is not JSON", "test query")

    def test_missing_required_field_raises_error(self):
        """Missing required field raises MalformedModelResponseError."""
        invalid_response = json.dumps({
            "is_multi_part": True,
            # Missing total_requirements and requirements
        })

        with pytest.raises(MalformedModelResponseError, match="Missing"):
            _parse_analysis_response(invalid_response, "test query")

    def test_inconsistent_counts_raises_error(self):
        """Inconsistent requirement count raises error."""
        invalid_response = json.dumps({
            "is_multi_part": True,
            "total_requirements": 3,
            "requirements": [
                {"aspect": "a", "question": None, "is_clear": True, "depends_on": None, "analysis": "test"}
            ]  # Only 1 requirement but total_requirements says 3
        })

        with pytest.raises(MalformedModelResponseError, match="does not match"):
            _parse_analysis_response(invalid_response, "test query")

    def test_zero_requirements_for_valid_query_raises_error(self):
        """Zero requirements for valid query raises error."""
        invalid_response = json.dumps({
            "is_multi_part": False,
            "total_requirements": 0,
            "requirements": []
        })

        with pytest.raises(MalformedModelResponseError, match="Cannot have zero requirements"):
            _parse_analysis_response(invalid_response, "valid query")

    @patch('app.agents.multi_part_analyzer._get_client')
    def test_empty_response_raises_error(self, mock_get_client):
        """Empty LLM response raises MalformedModelResponseError."""
        mock_response = MagicMock()
        mock_response.text = ""

        mock_client = MagicMock()
        mock_client.models.generate_content.return_value = mock_response
        mock_get_client.return_value = mock_client

        with pytest.raises(MalformedModelResponseError, match="empty"):
            analyze_query("test query")

    @patch('app.agents.multi_part_analyzer._get_client')
    def test_provider_failure_raises_generation_error(self, mock_get_client):
        """Provider failure raises GenerationError."""
        mock_client = MagicMock()
        mock_client.models.generate_content.side_effect = Exception("API failure")
        mock_get_client.return_value = mock_client

        with pytest.raises(GenerationError, match="Multi-part query analysis failed"):
            analyze_query("test query")


class TestConversionToClarificationRequirements:
    """Test conversion to ClarificationRequirement data model."""

    def test_convert_clear_requirements(self):
        """Convert clear requirements to ClarificationRequirement objects."""
        analysis = {
            "is_multi_part": True,
            "total_requirements": 2,
            "requirements": [
                {
                    "aspect": "python_comparison",
                    "question": None,
                    "is_clear": True,
                    "depends_on": None,
                    "analysis": "Clear"
                },
                {
                    "aspect": "java_comparison",
                    "question": None,
                    "is_clear": True,
                    "depends_on": "python_comparison",
                    "analysis": "Clear"
                }
            ]
        }

        reqs = convert_to_clarification_requirements(analysis)

        assert len(reqs) == 2
        assert isinstance(reqs[0], ClarificationRequirement)
        assert reqs[0].aspect == "python_comparison"
        assert reqs[0].resolved is True  # is_clear maps to resolved
        assert reqs[0].response is None

    def test_convert_ambiguous_requirements(self):
        """Convert ambiguous requirements with questions."""
        analysis = {
            "is_multi_part": True,
            "total_requirements": 2,
            "requirements": [
                {
                    "aspect": "time_period",
                    "question": "Which fiscal year?",
                    "is_clear": False,
                    "depends_on": None,
                    "analysis": "Ambiguous"
                },
                {
                    "aspect": "scope",
                    "question": "Which product line?",
                    "is_clear": False,
                    "depends_on": None,
                    "analysis": "Ambiguous"
                }
            ]
        }

        reqs = convert_to_clarification_requirements(analysis)

        assert len(reqs) == 2
        assert reqs[0].resolved is False
        assert reqs[0].question == "Which fiscal year?"
        assert reqs[1].resolved is False
        assert reqs[1].question == "Which product line?"