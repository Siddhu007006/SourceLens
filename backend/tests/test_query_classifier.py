"""Unit tests for query classification."""

import json
from unittest.mock import MagicMock, patch

import pytest

from app.core.exceptions import GenerationError, MalformedModelResponseError
from app.generation.query_classifier import (
    classify_query,
    _parse_classification_response,
)
from app.models.query_understanding import QueryClassification


class TestQueryClassificationModel:
    """Tests for the QueryClassification Pydantic model."""

    def test_valid_factual_query(self):
        """Factual queries must route to retrieval."""
        result = QueryClassification(
            query_type="factual",
            confidence=0.95,
            routing="retrieval",
            clarification_required=False,
            reason="Direct factual request",
            clarification_question=None,
        )
        assert result.query_type == "factual"
        assert result.routing == "retrieval"
        assert not result.clarification_required

    def test_valid_procedural_query(self):
        """Procedural queries must route to retrieval."""
        result = QueryClassification(
            query_type="procedural",
            confidence=0.88,
            routing="retrieval",
            clarification_required=False,
            reason="Requests steps or instructions",
            clarification_question=None,
        )
        assert result.query_type == "procedural"
        assert result.routing == "retrieval"

    def test_valid_comparative_query(self):
        """Comparative queries must route to retrieval."""
        result = QueryClassification(
            query_type="comparative",
            confidence=0.92,
            routing="retrieval",
            clarification_required=False,
            reason="Explicit comparison request",
            clarification_question=None,
        )
        assert result.query_type == "comparative"

    def test_valid_ambiguous_query(self):
        """Ambiguous queries must route to clarification with clarification_question."""
        result = QueryClassification(
            query_type="ambiguous",
            confidence=0.60,
            routing="clarification",
            clarification_required=True,
            reason="Unclear reference without context",
            clarification_question="What topic are you referring to?",
        )
        assert result.query_type == "ambiguous"
        assert result.routing == "clarification"
        assert result.clarification_required
        assert result.clarification_question

    def test_confidence_boundaries(self):
        """Confidence must be between 0.0 and 1.0."""
        # Valid boundaries
        QueryClassification(
            query_type="factual",
            confidence=0.0,
            routing="retrieval",
            clarification_required=False,
            reason="test",
        )
        QueryClassification(
            query_type="factual",
            confidence=1.0,
            routing="retrieval",
            clarification_required=False,
            reason="test",
        )

    def test_ambiguous_missing_clarification_question(self):
        """Ambiguous queries must include clarification_question."""
        with pytest.raises(ValueError, match="clarification_question"):
            QueryClassification(
                query_type="ambiguous",
                confidence=0.60,
                routing="clarification",
                clarification_required=True,
                reason="Unclear",
                clarification_question=None,
            )

    def test_ambiguous_wrong_routing(self):
        """Ambiguous queries must route to clarification, not retrieval."""
        with pytest.raises(ValueError, match="must route to 'clarification'"):
            QueryClassification(
                query_type="ambiguous",
                confidence=0.60,
                routing="retrieval",
                clarification_required=True,
                reason="Unclear",
                clarification_question="What?",
            )

    def test_ambiguous_clarification_not_required(self):
        """Ambiguous queries must have clarification_required=True."""
        with pytest.raises(ValueError, match="clarification_required=True"):
            QueryClassification(
                query_type="ambiguous",
                confidence=0.60,
                routing="clarification",
                clarification_required=False,
                reason="Unclear",
                clarification_question="What?",
            )

    def test_factual_cannot_route_to_clarification(self):
        """Non-ambiguous queries must route to retrieval."""
        with pytest.raises(ValueError, match="must route to 'retrieval'"):
            QueryClassification(
                query_type="factual",
                confidence=0.95,
                routing="clarification",
                clarification_required=False,
                reason="test",
            )

    def test_factual_cannot_require_clarification(self):
        """Factual queries must have clarification_required=False."""
        with pytest.raises(ValueError, match="clarification_required=False"):
            QueryClassification(
                query_type="factual",
                confidence=0.95,
                routing="retrieval",
                clarification_required=True,
                reason="test",
            )

    def test_invalid_query_type(self):
        """Invalid query_type must be rejected."""
        with pytest.raises(ValueError, match="query_type must be one of"):
            QueryClassification(
                query_type="invalid",
                confidence=0.90,
                routing="retrieval",
                clarification_required=False,
                reason="test",
            )

    def test_invalid_routing(self):
        """Invalid routing must be rejected."""
        with pytest.raises(ValueError, match="routing must be one of"):
            QueryClassification(
                query_type="factual",
                confidence=0.90,
                routing="invalid",
                clarification_required=False,
                reason="test",
            )

    def test_confidence_too_high(self):
        """Confidence > 1.0 must be rejected."""
        with pytest.raises(ValueError):
            QueryClassification(
                query_type="factual",
                confidence=1.1,
                routing="retrieval",
                clarification_required=False,
                reason="test",
            )

    def test_confidence_too_low(self):
        """Confidence < 0.0 must be rejected."""
        with pytest.raises(ValueError):
            QueryClassification(
                query_type="factual",
                confidence=-0.1,
                routing="retrieval",
                clarification_required=False,
                reason="test",
            )

    def test_extra_fields_rejected(self):
        """Unexpected fields must be rejected."""
        with pytest.raises(ValueError, match="extra"):
            QueryClassification(
                query_type="factual",
                confidence=0.90,
                routing="retrieval",
                clarification_required=False,
                reason="test",
                unexpected_field="value",
            )


class TestParseClassificationResponse:
    """Tests for JSON parsing of model responses."""

    def test_parse_valid_json(self):
        """Parse valid classification JSON."""
        text = json.dumps({
            "query_type": "factual",
            "confidence": 0.95,
            "routing": "retrieval",
            "clarification_required": False,
            "reason": "Direct factual request",
            "clarification_question": None,
        })
        result = _parse_classification_response(text)
        assert result.query_type == "factual"
        assert result.confidence == 0.95

    def test_parse_with_code_fence(self):
        """Parse JSON with markdown code fences."""
        text = '''```json
{
  "query_type": "procedural",
  "confidence": 0.88,
  "routing": "retrieval",
  "clarification_required": false,
  "reason": "Steps requested",
  "clarification_question": null
}
```'''
        result = _parse_classification_response(text)
        assert result.query_type == "procedural"

    def test_parse_ambiguous_with_question(self):
        """Parse ambiguous query with clarification question."""
        text = json.dumps({
            "query_type": "ambiguous",
            "confidence": 0.65,
            "routing": "clarification",
            "clarification_required": True,
            "reason": "Unclear reference",
            "clarification_question": "Which policy are you asking about?",
        })
        result = _parse_classification_response(text)
        assert result.query_type == "ambiguous"
        assert result.clarification_question == "Which policy are you asking about?"

    def test_parse_invalid_json(self):
        """Invalid JSON must raise MalformedModelResponseError."""
        with pytest.raises(MalformedModelResponseError):
            _parse_classification_response("not valid json")

    def test_parse_json_with_extra_text(self):
        """Extract JSON from text with surrounding content."""
        text = '''Some explanation text here...
{
  "query_type": "factual",
  "confidence": 0.90,
  "routing": "retrieval",
  "clarification_required": false,
  "reason": "Fact request",
  "clarification_question": null
}
More text here...'''
        result = _parse_classification_response(text)
        assert result.query_type == "factual"

    def test_parse_missing_required_field(self):
        """Missing required fields must raise error."""
        text = json.dumps({
            "query_type": "factual",
            "confidence": 0.90,
            # Missing required fields
        })
        with pytest.raises(MalformedModelResponseError):
            _parse_classification_response(text)

    def test_parse_invalid_query_type_value(self):
        """Invalid query_type value must raise error."""
        text = json.dumps({
            "query_type": "invalid_type",
            "confidence": 0.90,
            "routing": "retrieval",
            "clarification_required": False,
            "reason": "test",
            "clarification_question": None,
        })
        with pytest.raises(MalformedModelResponseError):
            _parse_classification_response(text)

    def test_parse_ambiguous_without_clarification_question(self):
        """Ambiguous without clarification_question must raise error."""
        text = json.dumps({
            "query_type": "ambiguous",
            "confidence": 0.65,
            "routing": "clarification",
            "clarification_required": True,
            "reason": "test",
            "clarification_question": None,
        })
        with pytest.raises(MalformedModelResponseError):
            _parse_classification_response(text)


class TestClassifyQuery:
    """Integration tests for classify_query with mocked Gemini."""

    def test_classify_factual_query(self):
        """Successfully classify a factual query."""
        result = classify_query("What is the remote work policy?")
        assert result.query_type == "factual"
        assert result.routing == "retrieval"
        assert 0.0 <= result.confidence <= 1.0

    def test_classify_procedural_query(self):
        """Successfully classify a procedural query."""
        result = classify_query("How do I request time off?")
        assert result.query_type in ["factual", "procedural", "comparative", "ambiguous"]
        assert result.routing in ["retrieval", "clarification"]

    def test_classify_with_conversation_history(self):
        """Classification includes conversation history for context."""
        history = [
            {"role": "user", "content": "Tell me about policies."},
            {"role": "assistant", "content": "We have several policies."},
        ]
        result = classify_query("And how do I apply for it?", conversation_history=history)
        assert result.query_type in ["factual", "procedural", "comparative", "ambiguous"]

    def test_classify_empty_query(self):
        """Empty query must raise GenerationError."""
        with pytest.raises(GenerationError, match="must not be empty"):
            classify_query("")

    def test_classify_whitespace_only_query(self):
        """Whitespace-only query must raise GenerationError."""
        with pytest.raises(GenerationError, match="must not be empty"):
            classify_query("   ")

    def test_classify_with_mocked_response(self):
        """Test classification with fully mocked Gemini response."""
        expected_response = {
            "query_type": "factual",
            "confidence": 0.95,
            "routing": "retrieval",
            "clarification_required": False,
            "reason": "Direct factual request about policy",
            "clarification_question": None,
        }

        with patch("app.generation.query_classifier._get_client") as mock_client_factory:
            mock_client = MagicMock()
            mock_client.models.generate_content.return_value = MagicMock(
                text=json.dumps(expected_response)
            )
            mock_client_factory.return_value = mock_client

            result = classify_query("What is the remote work policy?")
            assert result.query_type == "factual"
            assert result.confidence == 0.95
            assert result.routing == "retrieval"
            assert result.reason == "Direct factual request about policy"

    def test_classify_ambiguous_with_mocked_response(self):
        """Test classification of ambiguous query with mocked response."""
        expected_response = {
            "query_type": "ambiguous",
            "confidence": 0.70,
            "routing": "clarification",
            "clarification_required": True,
            "reason": "Unclear reference without prior context",
            "clarification_question": "Which policy or topic are you asking about?",
        }

        with patch("app.generation.query_classifier._get_client") as mock_client_factory:
            mock_client = MagicMock()
            mock_client.models.generate_content.return_value = MagicMock(
                text=json.dumps(expected_response)
            )
            mock_client_factory.return_value = mock_client

            result = classify_query("What about that?")
            assert result.query_type == "ambiguous"
            assert result.routing == "clarification"
            assert result.clarification_required
            assert "policy" in result.clarification_question.lower()

    def test_classify_malformed_model_response(self):
        """Malformed model response must raise MalformedModelResponseError."""
        with patch("app.generation.query_classifier._get_client") as mock_client_factory:
            mock_client = MagicMock()
            mock_client.models.generate_content.return_value = MagicMock(
                text="This is not JSON at all"
            )
            mock_client_factory.return_value = mock_client

            with pytest.raises(MalformedModelResponseError):
                classify_query("What is the policy?")

    def test_classify_empty_model_response(self):
        """Empty model response must raise MalformedModelResponseError."""
        with patch("app.generation.query_classifier._get_client") as mock_client_factory:
            mock_client = MagicMock()
            mock_client.models.generate_content.return_value = MagicMock(text="")
            mock_client_factory.return_value = mock_client

            with pytest.raises(MalformedModelResponseError):
                classify_query("What is the policy?")

    def test_classify_comparative_query(self):
        """Successfully classify a comparative query."""
        expected_response = {
            "query_type": "comparative",
            "confidence": 0.92,
            "routing": "retrieval",
            "clarification_required": False,
            "reason": "Explicit comparison between vacation and sick leave",
            "clarification_question": None,
        }

        with patch("app.generation.query_classifier._get_client") as mock_client_factory:
            mock_client = MagicMock()
            mock_client.models.generate_content.return_value = MagicMock(
                text=json.dumps(expected_response)
            )
            mock_client_factory.return_value = mock_client

            result = classify_query("What is the difference between vacation and sick leave?")
            assert result.query_type == "comparative"
            assert result.routing == "retrieval"