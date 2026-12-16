"""Tests for the abstention response detector."""
import pytest

from app.generation.abstention_detector import is_abstention_response, get_abstention_reason


class TestAbstentionDetector:
    """Test the abstention response detection logic."""

    def test_no_information_pattern(self):
        """Detect 'no information' patterns."""
        assert is_abstention_response("The provided documents do not contain information about X.")
        assert is_abstention_response("There is no information regarding Y in the context.")
        assert is_abstention_response("No information about Z was found.")

    def test_not_mentioned_pattern(self):
        """Detect 'not mentioned' patterns."""
        assert is_abstention_response("The topic is not mentioned in the provided documents.")
        assert is_abstention_response("This is not available in the context.")

    def test_insufficient_context_pattern(self):
        """Detect 'insufficient context' patterns."""
        assert is_abstention_response("The provided context is insufficient to answer this question.")
        assert is_abstention_response("Insufficient evidence to provide a complete answer.")

    def test_no_specific_policy_pattern(self):
        """Detect 'no specific X policy' pattern."""
        assert is_abstention_response("Based on the provided evidence, there is no specific social media access policy.")
        assert is_abstention_response("No specific pet leave policy is mentioned.")

    def test_non_abstention_response(self):
        """Non-abstention responses should return False."""
        assert not is_abstention_response("Employees are entitled to 10 days of sick leave per year.")
        assert not is_abstention_response("The password must be at least 12 characters long.")
        assert not is_abstention_response("To request leave, submit the form at least 2 weeks in advance.")

    def test_empty_response(self):
        """Empty responses should be treated as abstention."""
        assert is_abstention_response("")
        assert is_abstention_response("   ")

    def test_get_abstention_reason(self):
        """Extract abstention reason from answer."""
        reason = get_abstention_reason("The documents do not contain information about X.")
        assert reason is not None
        assert "not contain" in reason.lower()

    def test_get_abstention_reason_for_non_abstention(self):
        """Return None for non-abstention responses."""
        reason = get_abstention_reason("Employees get 10 days of sick leave.")
        assert reason is None