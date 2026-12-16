"""Unit tests for comparative_coverage module.

Tests the coverage assessment logic with mocked LLM responses.
No real Gemini API calls are made.
"""

import json
import pytest
from unittest.mock import Mock, patch

from app.generation.comparative_coverage import (
    assess_comparative_coverage,
    _extract_comparison_items,
    _assess_chunk_coverage,
    ComparisonItems,
    ChunkCoverage,
    CoverageResult,
)
from app.models.workflow import ChunkModel, RerankedChunk, ContextPackage


@pytest.fixture(autouse=True)
def reset_client_singleton():
    """Reset the module-level _CLIENT singleton before each test."""
    import app.generation.comparative_coverage as cov_module
    # Store original value
    original = cov_module._CLIENT
    # Reset to None before test
    cov_module._CLIENT = None
    yield
    # Restore after test
    cov_module._CLIENT = original


def _make_chunk(chunk_id: str, text: str, score: float = 0.75) -> RerankedChunk:
    """Helper to create a test chunk."""
    chunk = ChunkModel(
        chunk_id=chunk_id,
        document_id="doc1",
        filename="test.pdf",
        file_type="pdf",
        text=text,
    )
    return RerankedChunk(chunk=chunk, score=score, rerank_score=score)


def _make_context(chunks: list[RerankedChunk], question: str = "test query") -> ContextPackage:
    """Helper to create a test context."""
    return ContextPackage(
        question=question,
        rewritten_query=question,  # Same as question for tests
        selected_chunks=chunks,
    )


class TestItemExtraction:
    """Test comparison item extraction with mocked LLM responses."""

    @patch("app.generation.comparative_coverage._get_client")
    def test_extract_valid_comparison_items(self, mock_get_client):
        """Extract two clearly identifiable comparison items."""
        mock_response = Mock()
        mock_response.text = json.dumps({
            "item_a": "vacation leave",
            "item_b": "sick leave",
            "identifiable": True
        })

        mock_client = Mock()
        mock_client.models.generate_content.return_value = mock_response
        mock_get_client.return_value = mock_client

        result = _extract_comparison_items("Compare vacation leave and sick leave")

        assert result.item_a == "vacation leave"
        assert result.item_b == "sick leave"
        assert result.identifiable is True

    @patch("app.generation.comparative_coverage._get_client")
    def test_extract_unidentifiable_items(self, mock_get_client):
        """Handle query with unidentifiable comparison items."""
        mock_response = Mock()
        mock_response.text = json.dumps({
            "item_a": "unknown",
            "item_b": "unknown",
            "identifiable": False
        })

        mock_client = Mock()
        mock_client.models.generate_content.return_value = mock_response
        mock_get_client.return_value = mock_client

        result = _extract_comparison_items("Which is better?")

        assert result.identifiable is False

    @patch("app.generation.comparative_coverage._get_client")
    def test_extract_with_code_fence(self, mock_get_client):
        """Parse JSON wrapped in code fences."""
        mock_response = Mock()
        json_text = """```json
{
    "item_a": "Policy A",
    "item_b": "Policy B",
    "identifiable": true
}
```"""
        mock_response.text = json_text

        mock_client = Mock()
        mock_client.models.generate_content.return_value = mock_response
        mock_get_client.return_value = mock_client

        result = _extract_comparison_items("Compare Policy A and Policy B")

        assert result.item_a == "Policy A"
        assert result.item_b == "Policy B"
        assert result.identifiable is True

    @patch("app.generation.comparative_coverage._get_client")
    def test_extract_malformed_json(self, mock_get_client):
        """Handle malformed JSON response."""
        mock_response = Mock()
        mock_response.text = "{ invalid json"

        mock_client = Mock()
        mock_client.models.generate_content.return_value = mock_response
        mock_get_client.return_value = mock_client

        result = _extract_comparison_items("Compare A and B")

        # Should return unidentifiable due to parse error
        assert result.identifiable is False

    @patch("app.generation.comparative_coverage._get_client")
    def test_extract_empty_response(self, mock_get_client):
        """Handle empty LLM response."""
        mock_response = Mock()
        mock_response.text = ""

        mock_client = Mock()
        mock_client.models.generate_content.return_value = mock_response
        mock_get_client.return_value = mock_client

        result = _extract_comparison_items("Compare A and B")

        assert result.identifiable is False

    @patch("app.generation.comparative_coverage._get_client")
    def test_extract_llm_exception(self, mock_get_client):
        """Handle LLM API exception."""
        mock_client = Mock()
        mock_client.models.generate_content.side_effect = Exception("API error")
        mock_get_client.return_value = mock_client

        result = _extract_comparison_items("Compare A and B")

        # Should fail closed
        assert result.identifiable is False


class TestChunkCoverageAssessment:
    """Test chunk coverage assessment with mocked LLM responses."""

    @patch("app.generation.comparative_coverage._get_client")
    def test_assess_both_items_covered(self, mock_get_client):
        """Assess coverage when both items are covered."""
        chunks = [
            _make_chunk("ch1", "Vacation leave is 20 days"),
            _make_chunk("ch2", "Sick leave is 10 days"),
        ]
        context = _make_context(chunks)
        items = ComparisonItems(item_a="vacation leave", item_b="sick leave", identifiable=True)

        mock_response = Mock()
        mock_response.text = json.dumps([
            {"chunk_id": "ch1", "covers_item_a": True, "covers_item_b": False},
            {"chunk_id": "ch2", "covers_item_a": False, "covers_item_b": True},
        ])

        mock_client = Mock()
        mock_client.models.generate_content.return_value = mock_response
        mock_get_client.return_value = mock_client

        result = _assess_chunk_coverage(items, context)

        assert len(result) == 2
        assert result[0].chunk_id == "ch1"
        assert result[0].covers_item_a is True
        assert result[0].covers_item_b is False
        assert result[1].chunk_id == "ch2"
        assert result[1].covers_item_a is False
        assert result[1].covers_item_b is True

    @patch("app.generation.comparative_coverage._get_client")
    def test_assess_chunk_covers_both_items(self, mock_get_client):
        """Assess when a single chunk covers both items."""
        chunks = [
            _make_chunk("ch1", "Vacation: 20 days. Sick leave: 10 days."),
        ]
        context = _make_context(chunks)
        items = ComparisonItems(item_a="vacation", item_b="sick leave", identifiable=True)

        mock_response = Mock()
        mock_response.text = json.dumps([
            {"chunk_id": "ch1", "covers_item_a": True, "covers_item_b": True},
        ])

        mock_client = Mock()
        mock_client.models.generate_content.return_value = mock_response
        mock_get_client.return_value = mock_client

        result = _assess_chunk_coverage(items, context)

        assert len(result) == 1
        assert result[0].covers_item_a is True
        assert result[0].covers_item_b is True

    @patch("app.generation.comparative_coverage._get_client")
    def test_assess_fabricated_chunk_ids_rejected(self, mock_get_client):
        """Reject fabricated chunk IDs not in selected_chunks."""
        chunks = [
            _make_chunk("ch1", "Real chunk"),
        ]
        context = _make_context(chunks)
        items = ComparisonItems(item_a="A", item_b="B", identifiable=True)

        # LLM returns a fabricated chunk ID
        mock_response = Mock()
        mock_response.text = json.dumps([
            {"chunk_id": "ch1", "covers_item_a": True, "covers_item_b": False},
            {"chunk_id": "fabricated_id", "covers_item_a": False, "covers_item_b": True},
        ])

        mock_client = Mock()
        mock_client.models.generate_content.return_value = mock_response
        mock_get_client.return_value = mock_client

        result = _assess_chunk_coverage(items, context)

        # Only valid chunk should be in result
        assert len(result) == 1
        assert result[0].chunk_id == "ch1"

    @patch("app.generation.comparative_coverage._get_client")
    def test_assess_duplicate_chunk_ids(self, mock_get_client):
        """Handle duplicate chunk IDs in LLM response."""
        chunks = [
            _make_chunk("ch1", "Text"),
        ]
        context = _make_context(chunks)
        items = ComparisonItems(item_a="A", item_b="B", identifiable=True)

        # LLM returns same chunk twice
        mock_response = Mock()
        mock_response.text = json.dumps([
            {"chunk_id": "ch1", "covers_item_a": True, "covers_item_b": False},
            {"chunk_id": "ch1", "covers_item_a": True, "covers_item_b": True},
        ])

        mock_client = Mock()
        mock_client.models.generate_content.return_value = mock_response
        mock_get_client.return_value = mock_client

        result = _assess_chunk_coverage(items, context)

        # Both entries should be included (aggregation handles duplicates)
        assert len(result) == 2

    @patch("app.generation.comparative_coverage._get_client")
    def test_assess_empty_context(self, mock_get_client):
        """Handle empty selected_chunks."""
        context = _make_context([])
        items = ComparisonItems(item_a="A", item_b="B", identifiable=True)

        result = _assess_chunk_coverage(items, context)

        # Should return empty list without calling LLM
        assert result == []
        mock_get_client.assert_not_called()

    @patch("app.generation.comparative_coverage._get_client")
    def test_assess_malformed_json(self, mock_get_client):
        """Handle malformed JSON in coverage response."""
        chunks = [_make_chunk("ch1", "Text")]
        context = _make_context(chunks)
        items = ComparisonItems(item_a="A", item_b="B", identifiable=True)

        mock_response = Mock()
        mock_response.text = "[{ invalid"

        mock_client = Mock()
        mock_client.models.generate_content.return_value = mock_response
        mock_get_client.return_value = mock_client

        result = _assess_chunk_coverage(items, context)

        # Should return empty list on parse error
        assert result == []

    @patch("app.generation.comparative_coverage._get_client")
    def test_assess_llm_exception(self, mock_get_client):
        """Handle LLM exception during assessment."""
        chunks = [_make_chunk("ch1", "Text")]
        context = _make_context(chunks)
        items = ComparisonItems(item_a="A", item_b="B", identifiable=True)

        mock_client = Mock()
        mock_client.models.generate_content.side_effect = Exception("Timeout")
        mock_get_client.return_value = mock_client

        result = _assess_chunk_coverage(items, context)

        # Should return empty list on exception
        assert result == []


class TestCoverageAggregation:
    """Test coverage result aggregation for all five states."""

    @patch("app.generation.comparative_coverage._get_client")
    def test_both_covered_state(self, mock_get_client):
        """Coverage state: both_covered."""
        chunks = [
            _make_chunk("ch1", "Item A info"),
            _make_chunk("ch2", "Item B info"),
        ]
        context = _make_context(chunks, "Compare A and B")

        # Mock item extraction
        mock_extract_response = Mock()
        mock_extract_response.text = json.dumps({
            "item_a": "A", "item_b": "B", "identifiable": True
        })

        # Mock coverage assessment
        mock_assess_response = Mock()
        mock_assess_response.text = json.dumps([
            {"chunk_id": "ch1", "covers_item_a": True, "covers_item_b": False},
            {"chunk_id": "ch2", "covers_item_a": False, "covers_item_b": True},
        ])

        mock_client = Mock()
        mock_client.models.generate_content.side_effect = [
            mock_extract_response,
            mock_assess_response,
        ]
        mock_get_client.return_value = mock_client

        result = assess_comparative_coverage("Compare A and B", context)

        assert result.status == "both_covered"
        assert len(result.item_a_chunks) == 1
        assert len(result.item_b_chunks) == 1

    @patch("app.generation.comparative_coverage._get_client")
    def test_item_a_only_state(self, mock_get_client):
        """Coverage state: item_a_only."""
        chunks = [
            _make_chunk("ch1", "Only A info"),
            _make_chunk("ch2", "More A info"),
        ]
        context = _make_context(chunks, "Compare A and B")

        mock_extract_response = Mock()
        mock_extract_response.text = json.dumps({
            "item_a": "A", "item_b": "B", "identifiable": True
        })

        mock_assess_response = Mock()
        mock_assess_response.text = json.dumps([
            {"chunk_id": "ch1", "covers_item_a": True, "covers_item_b": False},
            {"chunk_id": "ch2", "covers_item_a": True, "covers_item_b": False},
        ])

        mock_client = Mock()
        mock_client.models.generate_content.side_effect = [
            mock_extract_response,
            mock_assess_response,
        ]
        mock_get_client.return_value = mock_client

        result = assess_comparative_coverage("Compare A and B", context)

        assert result.status == "item_a_only"
        assert len(result.item_a_chunks) == 2
        assert len(result.item_b_chunks) == 0

    @patch("app.generation.comparative_coverage._get_client")
    def test_item_b_only_state(self, mock_get_client):
        """Coverage state: item_b_only."""
        chunks = [
            _make_chunk("ch1", "Only B info"),
        ]
        context = _make_context(chunks, "Compare A and B")

        mock_extract_response = Mock()
        mock_extract_response.text = json.dumps({
            "item_a": "A", "item_b": "B", "identifiable": True
        })

        mock_assess_response = Mock()
        mock_assess_response.text = json.dumps([
            {"chunk_id": "ch1", "covers_item_a": False, "covers_item_b": True},
        ])

        mock_client = Mock()
        mock_client.models.generate_content.side_effect = [
            mock_extract_response,
            mock_assess_response,
        ]
        mock_get_client.return_value = mock_client

        result = assess_comparative_coverage("Compare A and B", context)

        assert result.status == "item_b_only"
        assert len(result.item_a_chunks) == 0
        assert len(result.item_b_chunks) == 1

    @patch("app.generation.comparative_coverage._get_client")
    def test_neither_state(self, mock_get_client):
        """Coverage state: neither."""
        chunks = [
            _make_chunk("ch1", "Unrelated info"),
        ]
        context = _make_context(chunks, "Compare A and B")

        mock_extract_response = Mock()
        mock_extract_response.text = json.dumps({
            "item_a": "A", "item_b": "B", "identifiable": True
        })

        mock_assess_response = Mock()
        mock_assess_response.text = json.dumps([
            {"chunk_id": "ch1", "covers_item_a": False, "covers_item_b": False},
        ])

        mock_client = Mock()
        mock_client.models.generate_content.side_effect = [
            mock_extract_response,
            mock_assess_response,
        ]
        mock_get_client.return_value = mock_client

        result = assess_comparative_coverage("Compare A and B", context)

        assert result.status == "neither"
        assert len(result.item_a_chunks) == 0
        assert len(result.item_b_chunks) == 0

    @patch("app.generation.comparative_coverage._get_client")
    def test_unidentifiable_state(self, mock_get_client):
        """Coverage state: unidentifiable."""
        chunks = [_make_chunk("ch1", "Text")]
        context = _make_context(chunks, "Which is better?")

        mock_extract_response = Mock()
        mock_extract_response.text = json.dumps({
            "item_a": "unknown", "item_b": "unknown", "identifiable": False
        })

        mock_client = Mock()
        mock_client.models.generate_content.return_value = mock_extract_response
        mock_get_client.return_value = mock_client

        result = assess_comparative_coverage("Which is better?", context)

        assert result.status == "unidentifiable"


class TestFailClosedBehavior:
    """Test that errors and edge cases fail closed."""

    @patch("app.generation.comparative_coverage._get_client")
    def test_chunk_mentions_both_but_supports_only_one(self, mock_get_client):
        """Chunk mentions both items but only substantively supports one."""
        chunks = [
            _make_chunk("ch1", "Unlike sick leave, vacation is 20 days"),
        ]
        context = _make_context(chunks, "Compare vacation and sick leave")

        mock_extract_response = Mock()
        mock_extract_response.text = json.dumps({
            "item_a": "vacation", "item_b": "sick leave", "identifiable": True
        })

        # LLM should mark only vacation as covered (sick leave just mentioned)
        mock_assess_response = Mock()
        mock_assess_response.text = json.dumps([
            {"chunk_id": "ch1", "covers_item_a": True, "covers_item_b": False},
        ])

        mock_client = Mock()
        mock_client.models.generate_content.side_effect = [
            mock_extract_response,
            mock_assess_response,
        ]
        mock_get_client.return_value = mock_client

        result = assess_comparative_coverage("Compare vacation and sick leave", context)

        assert result.status == "item_a_only"  # Only vacation substantively covered

    @patch("app.generation.comparative_coverage._get_client")
    def test_all_fabricated_ids_result_in_neither(self, mock_get_client):
        """All fabricated chunk IDs should result in neither state."""
        chunks = [
            _make_chunk("ch1", "Real chunk"),
        ]
        context = _make_context(chunks, "Compare A and B")

        mock_extract_response = Mock()
        mock_extract_response.text = json.dumps({
            "item_a": "A", "item_b": "B", "identifiable": True
        })

        # All returned IDs are fabricated
        mock_assess_response = Mock()
        mock_assess_response.text = json.dumps([
            {"chunk_id": "fake1", "covers_item_a": True, "covers_item_b": False},
            {"chunk_id": "fake2", "covers_item_a": False, "covers_item_b": True},
        ])

        mock_client = Mock()
        mock_client.models.generate_content.side_effect = [
            mock_extract_response,
            mock_assess_response,
        ]
        mock_get_client.return_value = mock_client

        result = assess_comparative_coverage("Compare A and B", context)

        # No valid chunks, so neither
        assert result.status == "neither"

    @patch("app.generation.comparative_coverage._get_client")
    def test_empty_coverage_list_produces_neither(self, mock_get_client):
        """Empty coverage assessment produces neither state."""
        chunks = [_make_chunk("ch1", "Text")]
        context = _make_context(chunks, "Compare A and B")

        mock_extract_response = Mock()
        mock_extract_response.text = json.dumps({
            "item_a": "A", "item_b": "B", "identifiable": True
        })

        # Empty array response
        mock_assess_response = Mock()
        mock_assess_response.text = json.dumps([])

        mock_client = Mock()
        mock_client.models.generate_content.side_effect = [
            mock_extract_response,
            mock_assess_response,
        ]
        mock_get_client.return_value = mock_client

        result = assess_comparative_coverage("Compare A and B", context)

        assert result.status == "neither"

    @patch("app.generation.comparative_coverage._get_client")
    def test_extraction_failure_cannot_produce_both_covered(self, mock_get_client):
        """Extraction failure returns unidentifiable, never both_covered."""
        chunks = [_make_chunk("ch1", "Text")]
        context = _make_context(chunks, "Compare A and B")

        mock_client = Mock()
        mock_client.models.generate_content.side_effect = Exception("API error")
        mock_get_client.return_value = mock_client

        result = assess_comparative_coverage("Compare A and B", context)

        assert result.status == "unidentifiable"
        assert result.status != "both_covered"

    @patch("app.generation.comparative_coverage._get_client")
    def test_assessment_failure_cannot_produce_both_covered(self, mock_get_client):
        """Assessment failure produces neither, never both_covered."""
        chunks = [_make_chunk("ch1", "Text")]
        context = _make_context(chunks, "Compare A and B")

        mock_extract_response = Mock()
        mock_extract_response.text = json.dumps({
            "item_a": "A", "item_b": "B", "identifiable": True
        })

        mock_client = Mock()
        # First call succeeds, second fails
        mock_client.models.generate_content.side_effect = [
            mock_extract_response,
            Exception("Timeout"),
        ]
        mock_get_client.return_value = mock_client

        result = assess_comparative_coverage("Compare A and B", context)

        assert result.status == "neither"
        assert result.status != "both_covered"

    @patch("app.generation.comparative_coverage._get_client")
    def test_unknown_coverage_always_fails_closed(self, mock_get_client):
        """Any unknown or unverifiable result fails closed."""
        chunks = [_make_chunk("ch1", "Text")]
        context = _make_context(chunks, "Compare A and B")

        # Various failure scenarios
        scenarios = [
            (Exception("Network error"), "unidentifiable"),
            (Mock(text=""), "unidentifiable"),
            (Mock(text="{invalid}"), "unidentifiable"),
        ]

        for error_response, expected_status in scenarios:
            mock_client = Mock()
            if isinstance(error_response, Exception):
                mock_client.models.generate_content.side_effect = error_response
            else:
                mock_client.models.generate_content.return_value = error_response
            mock_get_client.return_value = mock_client

            result = assess_comparative_coverage("Compare A and B", context)

            # Should never produce both_covered on failure
            assert result.status in ["unidentifiable", "neither"]
            assert result.status != "both_covered"