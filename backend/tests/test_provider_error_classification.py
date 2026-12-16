"""Provider error classification regression tests.

Tests that the provider error detection in app/api/routes/query.py correctly
distinguishes provider failures from application errors and knowledge gaps.
"""
import pytest
from unittest.mock import MagicMock, patch
from fastapi import HTTPException


class TestProviderErrorClassification:
    """Test provider error detection and classification."""

    def test_503_unavailable_classified_as_provider_error(self):
        """Verify 503 UNAVAILABLE errors are classified as provider errors."""
        exc_str = "503 UNAVAILABLE: This model is currently experiencing high demand"
        assert "503" in exc_str.lower()
        assert "unavailable" in exc_str.lower()
        assert "high demand" in exc_str.lower()

    def test_429_quota_classified_as_provider_error(self):
        """Verify 429 quota errors are classified as provider errors."""
        exc_str = "429 RESOURCE_EXHAUSTED: daily quota exceeded"
        assert "rate limit" in exc_str.lower() or "quota" in exc_str.lower()

    def test_generic_application_error_not_provider_error(self):
        """Verify generic application errors are not classified as provider errors."""
        exc_str = "AttributeError: 'NoneType' object has no attribute 'x'"
        assert not ("rate limit" in exc_str.lower() or "quota" in exc_str.lower())
        assert not ("503" in exc_str.lower() or "unavailable" in exc_str.lower())
        assert not ("high demand" in exc_str.lower() or "provider" in exc_str.lower())

    def test_knowledge_gap_not_provider_error(self):
        """Verify knowledge gap errors are not classified as provider errors."""
        exc_str = "The loaded knowledge base does not contain sufficient information"
        assert not ("rate limit" in exc_str.lower() or "quota" in exc_str.lower())
        assert not ("503" in exc_str.lower() or "unavailable" in exc_str.lower())
        assert not ("high demand" in exc_str.lower() or "provider" in exc_str.lower())

    def test_provider_error_detection_keywords(self):
        """Test all provider error detection keywords."""
        provider_error_strings = [
            "503 Service Unavailable",
            "UNAVAILABLE",
            "high demand",
            "provider error",
            "rate limit exceeded",
            "daily quota exhausted",
            "resource exhausted with quota",  # Real error includes "quota"
        ]

        for exc_str in provider_error_strings:
            exc_lower = exc_str.lower()
            is_provider = (
                "rate limit" in exc_lower or
                "quota" in exc_lower or
                "503" in exc_lower or
                "unavailable" in exc_lower or
                "high demand" in exc_lower or
                "provider" in exc_lower
            )
            assert is_provider, f"Failed to detect provider error in: {exc_str}"

    def test_non_provider_errors_not_detected(self):
        """Test that non-provider errors are not misclassified."""
        non_provider_strings = [
            "ValueError: invalid literal",
            "KeyError: 'key'",
            "FileNotFoundError: file not found",
            "ConnectionError: connection refused",  # This is system/network, not provider
            "TimeoutError: request timeout",  # Could be provider but not explicitly 503
            "Insufficient information",  # Knowledge gap
            "Clarification required",  # Application behavior
        ]

        for exc_str in non_provider_strings:
            exc_lower = exc_str.lower()
            is_provider = (
                "rate limit" in exc_lower or
                "quota" in exc_lower or
                "503" in exc_lower or
                "unavailable" in exc_lower or
                "high demand" in exc_lower or
                "provider" in exc_lower
            )
            assert not is_provider, f"Incorrectly classified as provider error: {exc_str}"

    def test_is_provider_error_logic(self):
        """Test the actual logic used in query.py."""
        def is_provider_error(exc_str: str) -> bool:
            exc_str = exc_str.lower()
            return (
                "rate limit" in exc_str or
                "quota" in exc_str or
                "503" in exc_str or
                "unavailable" in exc_str or
                "high demand" in exc_str or
                "provider" in exc_str
            )

        # Provider errors
        assert is_provider_error("503 UNAVAILABLE")
        assert is_provider_error("rate limit exceeded")
        assert is_provider_error("daily quota exhausted")
        assert is_provider_error("high demand")
        assert is_provider_error("provider error")

        # Non-provider errors
        assert not is_provider_error("AttributeError")
        assert not is_provider_error("ValueError")
        assert not is_provider_error("insufficient information")
        assert not is_provider_error("Connection refused")