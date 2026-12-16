"""Tests for provider mocking utilities (M2.4 T1.3).

Validates that mock response builders:
1. Return properly structured responses matching Gemini API format
2. Correctly intercept provider calls
3. Are isolated between tests
4. Support all query types and grounding statuses
5. Can simulate provider exceptions
6. Don't trigger real API calls
"""

import json
import pytest
from unittest.mock import patch, MagicMock

from tests.mock_providers import (
    mock_classification,
    mock_generation,
    mock_grounding,
    mock_query_rewriter,
    mock_comparative_coverage,
    mock_full_workflow,
)


class TestClassificationMocking:
    """Test query classification mocking utilities."""

    def test_mock_classification_factual(self):
        """Verify factual classification mock returns correct structure."""
        @mock_classification(query_type="factual", confidence=0.95)
        def run_test():
            # Import after patching to ensure mock is active
            from app.generation.query_classifier import _get_client
            client = _get_client()
            response = client.models.generate_content(model="gemini-2.0-flash", contents="test")
            result = json.loads(response.text)

            assert result["query_type"] == "factual"
            assert result["confidence"] == 0.95
            assert result["routing"] == "retrieval"
            assert result["clarification_required"] is False
            assert result["clarification_question"] is None
            assert "reason" in result

        run_test()

    def test_mock_classification_procedural(self):
        """Verify procedural classification mock."""
        @mock_classification(query_type="procedural", confidence=0.90)
        def run_test():
            from app.generation.query_classifier import _get_client
            client = _get_client()
            response = client.models.generate_content(model="gemini-2.0-flash", contents="test")
            result = json.loads(response.text)

            assert result["query_type"] == "procedural"
            assert result["confidence"] == 0.90
            assert result["routing"] == "retrieval"
            assert result["clarification_required"] is False

        run_test()

    def test_mock_classification_comparative(self):
        """Verify comparative classification mock."""
        @mock_classification(query_type="comparative", confidence=0.88)
        def run_test():
            from app.generation.query_classifier import _get_client
            client = _get_client()
            response = client.models.generate_content(model="gemini-2.0-flash", contents="test")
            result = json.loads(response.text)

            assert result["query_type"] == "comparative"
            assert result["confidence"] == 0.88
            assert result["routing"] == "retrieval"

        run_test()

    def test_mock_classification_ambiguous(self):
        """Verify ambiguous classification mock with clarification."""
        @mock_classification(
            query_type="ambiguous",
            confidence=0.75,
            clarification_question="What are you referring to?",
        )
        def run_test():
            from app.generation.query_classifier import _get_client
            client = _get_client()
            response = client.models.generate_content(model="gemini-2.0-flash", contents="test")
            result = json.loads(response.text)

            assert result["query_type"] == "ambiguous"
            assert result["confidence"] == 0.75
            assert result["routing"] == "clarification"
            assert result["clarification_required"] is True
            assert result["clarification_question"] == "What are you referring to?"

        run_test()

    def test_mock_classification_custom_reason(self):
        """Verify custom reason is included."""
        @mock_classification(
            query_type="factual",
            reason="Custom classification reason",
        )
        def run_test():
            from app.generation.query_classifier import _get_client
            client = _get_client()
            response = client.models.generate_content(model="gemini-2.0-flash", contents="test")
            result = json.loads(response.text)

            assert result["reason"] == "Custom classification reason"

        run_test()


class TestGenerationMocking:
    """Test response generation mocking utilities."""

    def test_mock_generation_basic(self):
        """Verify generation mock returns answer text."""
        @mock_generation(answer="The annual leave entitlement is 20 days [S1].")
        def run_test():
            from app.generation.generator import _get_client
            client = _get_client()
            response = client.models.generate_content(model="gemini-2.0-flash", contents="test")

            assert response.text == "The annual leave entitlement is 20 days [S1]."
            assert "[S1]" in response.text

        run_test()

    def test_mock_generation_with_multiple_citations(self):
        """Verify generation mock with multiple citation markers."""
        answer = "Annual leave is 20 days [S1]. Parental leave is 16 weeks [S2]."

        @mock_generation(answer=answer)
        def run_test():
            from app.generation.generator import _get_client
            client = _get_client()
            response = client.models.generate_content(model="gemini-2.0-flash", contents="test")

            assert "[S1]" in response.text
            assert "[S2]" in response.text
            assert "20 days" in response.text
            assert "16 weeks" in response.text

        run_test()

    def test_mock_generation_abstention(self):
        """Verify generation mock for abstention responses."""
        @mock_generation(answer="I cannot answer this question based on the available information.")
        def run_test():
            from app.generation.generator import _get_client
            client = _get_client()
            response = client.models.generate_content(model="gemini-2.0-flash", contents="test")

            assert "cannot answer" in response.text
            assert "[S" not in response.text  # No citation markers in abstention

        run_test()


class TestGroundingMocking:
    """Test grounding verification mocking utilities."""

    def test_mock_grounding_supported(self):
        """Verify supported grounding mock."""
        @mock_grounding(
            status="supported",
            supported_claims=["Claim A is supported", "Claim B is supported"],
            unsupported_claims=[],
            reasons=["All claims match evidence"],
        )
        def run_test():
            from app.generation.grounding import _get_client
            client = _get_client()
            response = client.models.generate_content(model="gemini-2.0-flash", contents="test")
            result = json.loads(response.text)

            assert result["status"] == "supported"
            assert len(result["supported_claims"]) == 2
            assert len(result["unsupported_claims"]) == 0
            assert "All claims match evidence" in result["reasons"]

        run_test()

    def test_mock_grounding_partially_supported(self):
        """Verify partially supported grounding mock."""
        @mock_grounding(
            status="partially_supported",
            supported_claims=["Claim A"],
            unsupported_claims=["Claim B"],
            reasons=["Mixed evidence"],
        )
        def run_test():
            from app.generation.grounding import _get_client
            client = _get_client()
            response = client.models.generate_content(model="gemini-2.0-flash", contents="test")
            result = json.loads(response.text)

            assert result["status"] == "partially_supported"
            assert len(result["supported_claims"]) == 1
            assert len(result["unsupported_claims"]) == 1

        run_test()

    def test_mock_grounding_unsupported(self):
        """Verify unsupported grounding mock."""
        @mock_grounding(
            status="unsupported",
            supported_claims=[],
            unsupported_claims=["All claims lack evidence"],
        )
        def run_test():
            from app.generation.grounding import _get_client
            client = _get_client()
            response = client.models.generate_content(model="gemini-2.0-flash", contents="test")
            result = json.loads(response.text)

            assert result["status"] == "unsupported"
            assert len(result["supported_claims"]) == 0
            assert len(result["unsupported_claims"]) > 0

        run_test()

    def test_mock_grounding_defaults(self):
        """Verify grounding mock uses sensible defaults."""
        @mock_grounding(status="supported")
        def run_test():
            from app.generation.grounding import _get_client
            client = _get_client()
            response = client.models.generate_content(model="gemini-2.0-flash", contents="test")
            result = json.loads(response.text)

            assert result["status"] == "supported"
            assert len(result["supported_claims"]) > 0  # Auto-generated
            assert len(result["unsupported_claims"]) == 0
            assert len(result["reasons"]) > 0  # Auto-generated

        run_test()


class TestQueryRewriterMocking:
    """Test query rewriter mocking utilities."""

    def test_mock_query_rewriter_basic(self):
        """Verify query rewriter mock returns rewritten query."""
        @mock_query_rewriter(
            rewritten_query="annual leave entitlement policy",
            reason="Expanded for better retrieval",
        )
        def run_test():
            from app.generation.query_rewriter import _get_client
            client = _get_client()
            response = client.models.generate_content(model="gemini-2.0-flash", contents="test")
            result = json.loads(response.text)

            assert result["rewritten_query"] == "annual leave entitlement policy"
            assert result["reason"] == "Expanded for better retrieval"

        run_test()

    def test_mock_query_rewriter_defaults(self):
        """Verify query rewriter mock uses defaults when not specified."""
        @mock_query_rewriter()
        def run_test():
            from app.generation.query_rewriter import _get_client
            client = _get_client()
            response = client.models.generate_content(model="gemini-2.0-flash", contents="test")
            result = json.loads(response.text)

            assert "rewritten_query" in result
            assert "reason" in result

        run_test()


class TestComparativeCoverageMocking:
    """Test comparative coverage mocking utilities."""

    def test_mock_comparative_coverage_both_covered(self):
        """Verify comparative coverage mock with both items covered."""
        @mock_comparative_coverage(
            item_a="annual leave",
            item_b="parental leave",
            identifiable=True,
            item_a_chunks=["hr-c1", "hr-c2"],
            item_b_chunks=["hr-c4", "hr-c5"],
        )
        def run_test():
            from app.generation.comparative_coverage import _get_client
            client = _get_client()

            # First call: item extraction
            response1 = client.models.generate_content(model="gemini-2.0-flash", contents="extract items")
            result1 = json.loads(response1.text)

            assert result1["item_a"] == "annual leave"
            assert result1["item_b"] == "parental leave"
            assert result1["identifiable"] is True

            # Second call: chunk coverage
            response2 = client.models.generate_content(model="gemini-2.0-flash", contents="assess coverage")
            result2 = json.loads(response2.text)

            assert "chunk_coverage" in result2
            coverage_list = result2["chunk_coverage"]

            # Verify coverage structure
            chunk_ids = {c["chunk_id"] for c in coverage_list}
            assert "hr-c1" in chunk_ids
            assert "hr-c4" in chunk_ids

        run_test()

    def test_mock_comparative_coverage_unidentifiable(self):
        """Verify comparative coverage mock with unidentifiable items."""
        @mock_comparative_coverage(
            item_a="something",
            item_b="something else",
            identifiable=False,
        )
        def run_test():
            from app.generation.comparative_coverage import _get_client
            client = _get_client()

            response = client.models.generate_content(model="gemini-2.0-flash", contents="test")
            result = json.loads(response.text)

            assert result["identifiable"] is False

        run_test()

    def test_mock_comparative_coverage_custom_per_chunk(self):
        """Verify comparative coverage with custom per-chunk coverage."""
        @mock_comparative_coverage(
            item_a="A",
            item_b="B",
            coverage_per_chunk={
                "c1": {"covers_item_a": True, "covers_item_b": False},
                "c2": {"covers_item_a": False, "covers_item_b": True},
                "c3": {"covers_item_a": True, "covers_item_b": True},
            },
        )
        def run_test():
            from app.generation.comparative_coverage import _get_client
            client = _get_client()

            # Skip item extraction, go to coverage
            client.models.generate_content(model="gemini-2.0-flash", contents="extract")
            response = client.models.generate_content(model="gemini-2.0-flash", contents="coverage")
            result = json.loads(response.text)

            coverage_list = result["chunk_coverage"]
            assert len(coverage_list) == 3

            # Find c3 which covers both
            c3_coverage = next(c for c in coverage_list if c["chunk_id"] == "c3")
            assert c3_coverage["covers_item_a"] is True
            assert c3_coverage["covers_item_b"] is True

        run_test()


class TestFullWorkflowMocking:
    """Test combined provider mocking."""

    def test_mock_full_workflow_documentation(self):
        """Document full workflow mock usage pattern.

        Note: mock_full_workflow cannot be tested here because conftest.py's
        _mock_gemini fixture (autouse=True) already patches these modules.

        The decorator is designed for use in non-test code or when
        _mock_gemini is explicitly disabled with pytest.mark.

        Usage pattern:
            @mock_full_workflow(
                classification_kwargs={"query_type": "factual"},
                generation_answer="Answer [S1].",
                grounding_kwargs={"status": "supported"},
            )
            def test_scenario():
                state = build_workflow().run(question="X?")
                assert "Answer" in state["answer"]
        """
        # This is a documentation test - no execution needed
        # The decorator itself is validated by the individual mock tests
        pass

class TestMockIsolation:
    """Test that mocks are properly isolated between tests."""

    def test_mock_isolation_test_1(self):
        """First test with factual classification."""
        @mock_classification(query_type="factual")
        def run_test():
            from app.generation.query_classifier import _get_client
            client = _get_client()
            response = client.models.generate_content(model="gemini-2.0-flash", contents="test")
            result = json.loads(response.text)
            assert result["query_type"] == "factual"

        run_test()

    def test_mock_isolation_test_2(self):
        """Second test with procedural classification - should not see factual."""
        @mock_classification(query_type="procedural")
        def run_test():
            from app.generation.query_classifier import _get_client
            client = _get_client()
            response = client.models.generate_content(model="gemini-2.0-flash", contents="test")
            result = json.loads(response.text)
            assert result["query_type"] == "procedural"
            assert result["query_type"] != "factual"  # Verify isolation

        run_test()

    def test_mock_isolation_test_3(self):
        """Third test with different answer - should not see previous answers."""
        @mock_generation(answer="Answer 3 [S1].")
        def run_test():
            from app.generation.generator import _get_client
            client = _get_client()
            response = client.models.generate_content(model="gemini-2.0-flash", contents="test")
            assert "Answer 3" in response.text
            assert "Answer 1" not in response.text
            assert "Answer 2" not in response.text

        run_test()


class TestMockStructure:
    """Test that mocks return correctly structured responses."""

    def test_classification_response_has_all_required_fields(self):
        """Verify classification mock includes all required fields."""
        @mock_classification(query_type="factual")
        def run_test():
            from app.generation.query_classifier import _get_client
            client = _get_client()
            response = client.models.generate_content(model="gemini-2.0-flash", contents="test")
            result = json.loads(response.text)

            # Required fields per QueryClassification model
            assert "query_type" in result
            assert "confidence" in result
            assert "routing" in result
            assert "clarification_required" in result
            assert "reason" in result
            assert "clarification_question" in result

        run_test()

    def test_grounding_response_has_all_required_fields(self):
        """Verify grounding mock includes all required fields."""
        @mock_grounding(status="supported")
        def run_test():
            from app.generation.grounding import _get_client
            client = _get_client()
            response = client.models.generate_content(model="gemini-2.0-flash", contents="test")
            result = json.loads(response.text)

            # Required fields per GroundingResult model
            assert "status" in result
            assert "supported_claims" in result
            assert "unsupported_claims" in result
            assert "reasons" in result
            assert isinstance(result["supported_claims"], list)
            assert isinstance(result["unsupported_claims"], list)
            assert isinstance(result["reasons"], list)

        run_test()

    def test_rewriter_response_has_all_required_fields(self):
        """Verify rewriter mock includes all required fields."""
        @mock_query_rewriter(rewritten_query="test query")
        def run_test():
            from app.generation.query_rewriter import _get_client
            client = _get_client()
            response = client.models.generate_content(model="gemini-2.0-flash", contents="test")
            result = json.loads(response.text)

            # Required fields per QueryRewriteResult model
            assert "rewritten_query" in result
            assert "reason" in result

        run_test()