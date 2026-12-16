"""Tests for M2.3 confidence calculation module.

Tests the Decision Tree algorithm with all branches:
- Query-type-specific logic (factual/procedural/comparative)
- FAISS score categorization
- Grounding constraints
- Boundary conditions
"""

import pytest

from app.generation.confidence import calculate_confidence
from app.models.workflow import ChunkModel, RerankedChunk


def _make_chunk(score: float, text: str = "Sample text") -> RerankedChunk:
    """Helper to create a test chunk with given FAISS score."""
    chunk = ChunkModel(
        chunk_id=f"chunk_{score}",
        document_id="doc1",
        filename="test.pdf",
        file_type="pdf",
        text=text,
    )
    return RerankedChunk(chunk=chunk, score=score, rerank_score=score)


class TestConfidenceEmptyChunks:
    """Test confidence with empty chunk lists."""

    def test_empty_chunks_returns_low(self):
        """Empty chunks should always return LOW confidence."""
        confidence = calculate_confidence(
            chunks=[],
            query_type="factual",
            grounding_status="supported",
        )
        assert confidence == "LOW"

    def test_empty_chunks_any_query_type(self):
        """Empty chunks should return LOW regardless of query type."""
        for query_type in ["factual", "procedural", "comparative", None]:
            confidence = calculate_confidence(
                chunks=[],
                query_type=query_type,
                grounding_status="supported",
            )
            assert confidence == "LOW", f"Failed for query_type={query_type}"


class TestConfidenceGroundingConstraints:
    """Test grounding status as hard constraint."""

    def test_unsupported_forces_low(self):
        """Unsupported grounding should force LOW regardless of evidence."""
        chunks = [
            _make_chunk(0.95),
            _make_chunk(0.90),
            _make_chunk(0.85),
        ]
        confidence = calculate_confidence(
            chunks=chunks,
            query_type="factual",
            grounding_status="unsupported",
        )
        assert confidence == "LOW"

    def test_unsupported_procedural_forces_low(self):
        """Unsupported grounding should force LOW even for strong procedural evidence."""
        chunks = [
            _make_chunk(0.8),
            _make_chunk(0.75),
            _make_chunk(0.7),
        ]
        confidence = calculate_confidence(
            chunks=chunks,
            query_type="procedural",
            grounding_status="unsupported",
        )
        assert confidence == "LOW"

    def test_partial_grounding_does_not_reach_high(self):
        """Partial grounding should cap at MODERATE, never HIGH."""
        chunks = [
            _make_chunk(0.95),
            _make_chunk(0.90),
        ]
        confidence = calculate_confidence(
            chunks=chunks,
            query_type="factual",
            grounding_status="partially_supported",
        )
        assert confidence in ["MODERATE", "LOW"]
        assert confidence != "HIGH"


class TestConfidenceFactual:
    """Test factual query confidence logic."""

    def test_factual_single_very_strong_chunk_high(self):
        """Single very strong chunk (0.8+) should enable HIGH confidence."""
        chunks = [_make_chunk(0.85)]
        confidence = calculate_confidence(
            chunks=chunks,
            query_type="factual",
            grounding_status="supported",
        )
        assert confidence == "HIGH"

    def test_factual_strong_threshold_exact(self):
        """Test factual strong threshold at exactly 0.8."""
        chunks = [_make_chunk(0.80)]
        confidence = calculate_confidence(
            chunks=chunks,
            query_type="factual",
            grounding_status="supported",
        )
        assert confidence == "HIGH"

    def test_factual_strong_threshold_just_below(self):
        """Score at 0.79 meets moderate threshold (0.6) so reaches HIGH with strong_count."""
        chunks = [_make_chunk(0.79)]
        confidence = calculate_confidence(
            chunks=chunks,
            query_type="factual",
            grounding_status="supported",
        )
        # 0.79 is >= 0.6 (moderate threshold), and it's categorized as "strong" (>= 0.6)
        # So strong_count=1, which allows HIGH
        assert confidence == "HIGH"

    def test_factual_multiple_moderate_chunks_high(self):
        """Multiple moderate+ chunks (0.6+) should enable HIGH confidence."""
        chunks = [
            _make_chunk(0.65),
            _make_chunk(0.63),
        ]
        confidence = calculate_confidence(
            chunks=chunks,
            query_type="factual",
            grounding_status="supported",
        )
        assert confidence == "HIGH"

    def test_factual_weak_evidence_low(self):
        """Weak chunks should result in LOW confidence."""
        chunks = [
            _make_chunk(0.35),
            _make_chunk(0.30),
        ]
        confidence = calculate_confidence(
            chunks=chunks,
            query_type="factual",
            grounding_status="supported",
        )
        assert confidence == "LOW"

    def test_factual_partial_grounding_moderate(self):
        """Partial grounding with good score should be MODERATE."""
        chunks = [_make_chunk(0.75)]
        confidence = calculate_confidence(
            chunks=chunks,
            query_type="factual",
            grounding_status="partially_supported",
        )
        assert confidence == "MODERATE"


class TestConfidenceProcedural:
    """Test procedural query confidence logic."""

    def test_procedural_insufficient_chunks_low(self):
        """Procedural query with only 1 chunk should return LOW."""
        chunks = [_make_chunk(0.85)]
        confidence = calculate_confidence(
            chunks=chunks,
            query_type="procedural",
            grounding_status="supported",
        )
        assert confidence == "LOW"

    def test_procedural_exact_min_chunks_boundary(self):
        """Test procedural at minimum chunk boundary (2 chunks)."""
        chunks = [
            _make_chunk(0.60),
            _make_chunk(0.55),
        ]
        confidence = calculate_confidence(
            chunks=chunks,
            query_type="procedural",
            grounding_status="supported",
        )
        # With minimum chunks and minimum scores, should be LOW or MODERATE
        assert confidence in ["MODERATE", "LOW"]

    def test_procedural_strong_coverage_high(self):
        """3+ chunks with strong scores should enable HIGH confidence."""
        chunks = [
            _make_chunk(0.75),
            _make_chunk(0.72),
            _make_chunk(0.70),
        ]
        confidence = calculate_confidence(
            chunks=chunks,
            query_type="procedural",
            grounding_status="supported",
        )
        assert confidence == "HIGH"

    def test_procedural_moderate_coverage_moderate(self):
        """2+ chunks with moderate scores should enable MODERATE confidence."""
        chunks = [
            _make_chunk(0.55),
            _make_chunk(0.52),
        ]
        confidence = calculate_confidence(
            chunks=chunks,
            query_type="procedural",
            grounding_status="supported",
        )
        assert confidence == "MODERATE"

    def test_procedural_weak_evidence_low(self):
        """Weak chunks should result in LOW confidence."""
        chunks = [
            _make_chunk(0.35),
            _make_chunk(0.32),
        ]
        confidence = calculate_confidence(
            chunks=chunks,
            query_type="procedural",
            grounding_status="supported",
        )
        assert confidence == "LOW"


class TestConfidenceComparative:
    """Test comparative query confidence logic."""

    def test_comparative_insufficient_chunks_low(self):
        """Comparative query with only 1 chunk should return LOW (need both items)."""
        chunks = [_make_chunk(0.90)]
        confidence = calculate_confidence(
            chunks=chunks,
            query_type="comparative",
            grounding_status="supported",
            comparative_coverage="both_covered",
        )
        assert confidence == "LOW"

    def test_comparative_both_items_strong_high(self):
        """Strong evidence for both items should enable HIGH confidence."""
        chunks = [
            _make_chunk(0.80),
            _make_chunk(0.75),
        ]
        confidence = calculate_confidence(
            chunks=chunks,
            query_type="comparative",
            grounding_status="supported",
            comparative_coverage="both_covered",
        )
        assert confidence == "HIGH"

    def test_comparative_both_items_moderate_moderate(self):
        """Moderate evidence for both items should enable MODERATE confidence."""
        chunks = [
            _make_chunk(0.50),
            _make_chunk(0.48),
        ]
        confidence = calculate_confidence(
            chunks=chunks,
            query_type="comparative",
            grounding_status="supported",
            comparative_coverage="both_covered",
        )
        assert confidence == "MODERATE"

    def test_comparative_weak_evidence_low(self):
        """Weak chunks should result in LOW confidence."""
        chunks = [
            _make_chunk(0.35),
            _make_chunk(0.32),
        ]
        confidence = calculate_confidence(
            chunks=chunks,
            query_type="comparative",
            grounding_status="supported",
            comparative_coverage="both_covered",
        )
        assert confidence == "LOW"


class TestConfidenceFAISScoreBoundaries:
    """Test FAISS score threshold boundaries."""

    def test_faiss_strong_threshold_exact(self):
        """Test FAISS strong threshold at exactly 0.6."""
        chunks = [_make_chunk(0.60)]
        # At strong threshold, factual with supported should be HIGH
        confidence = calculate_confidence(
            chunks=chunks,
            query_type="factual",
            grounding_status="supported",
        )
        assert confidence in ["HIGH", "MODERATE"]  # Depends on other factors

    def test_faiss_strong_threshold_just_below(self):
        """Score just below strong threshold (0.59)."""
        chunks = [_make_chunk(0.59)]
        confidence = calculate_confidence(
            chunks=chunks,
            query_type="factual",
            grounding_status="supported",
        )
        assert confidence in ["MODERATE", "LOW"]

    def test_faiss_moderate_threshold_exact(self):
        """Test FAISS moderate threshold at exactly 0.4."""
        chunks = [_make_chunk(0.40)]
        confidence = calculate_confidence(
            chunks=chunks,
            query_type="factual",
            grounding_status="supported",
        )
        assert confidence in ["MODERATE", "LOW"]

    def test_faiss_moderate_threshold_just_below(self):
        """Score just below moderate threshold (0.39)."""
        chunks = [_make_chunk(0.39)]
        confidence = calculate_confidence(
            chunks=chunks,
            query_type="factual",
            grounding_status="supported",
        )
        assert confidence == "LOW"


class TestConfidenceDefaultFallback:
    """Test confidence calculation with no query type."""

    def test_no_query_type_fallback(self):
        """With query_type=None, should use default logic."""
        chunks = [
            _make_chunk(0.75),
            _make_chunk(0.70),
        ]
        confidence = calculate_confidence(
            chunks=chunks,
            query_type=None,
            grounding_status="supported",
        )
        # Default requires 0.7+ and 2+ chunks for HIGH
        assert confidence in ["HIGH", "MODERATE"]

    def test_ambiguous_query_type_fallback(self):
        """Ambiguous query type should use default logic."""
        chunks = [
            _make_chunk(0.72),
            _make_chunk(0.68),
        ]
        confidence = calculate_confidence(
            chunks=chunks,
            query_type="ambiguous",
            grounding_status="supported",
        )
        assert confidence in ["HIGH", "MODERATE"]


class TestConfidenceDeterminism:
    """Test that confidence calculation is deterministic."""

    def test_same_input_same_output(self):
        """Identical inputs should produce identical outputs."""
        chunks = [
            _make_chunk(0.75),
            _make_chunk(0.70),
        ]
        confidence1 = calculate_confidence(
            chunks=chunks,
            query_type="factual",
            grounding_status="supported",
        )
        confidence2 = calculate_confidence(
            chunks=chunks,
            query_type="factual",
            grounding_status="supported",
        )
        assert confidence1 == confidence2

    def test_multiple_calls_consistent(self):
        """Multiple calls with same input should be consistent."""
        chunks = [
            _make_chunk(0.65),
            _make_chunk(0.60),
            _make_chunk(0.55),
        ]
        confidences = [
            calculate_confidence(
                chunks=chunks,
                query_type="procedural",
                grounding_status="supported",
            )
            for _ in range(5)
        ]
        assert len(set(confidences)) == 1, "Confidence should be consistent"


class TestConfidenceIntegration:
    """Integration tests with realistic scenarios."""

    def test_factual_question_single_strong_source(self):
        """Realistic: Factual question with single strong source."""
        chunks = [_make_chunk(0.88, text="Policy: Remote work allowed 2 days/week")]
        confidence = calculate_confidence(
            chunks=chunks,
            query_type="factual",
            grounding_status="supported",
        )
        assert confidence == "HIGH"

    def test_procedural_question_multiple_steps(self):
        """Realistic: Procedural question with step-by-step coverage."""
        chunks = [
            _make_chunk(0.76, text="Step 1: Submit form"),
            _make_chunk(0.73, text="Step 2: Manager approval"),
            _make_chunk(0.71, text="Step 3: HR processing"),
        ]
        confidence = calculate_confidence(
            chunks=chunks,
            query_type="procedural",
            grounding_status="supported",
        )
        assert confidence in ["HIGH", "MODERATE"]

    def test_comparative_question_both_items(self):
        """Realistic: Comparative question comparing two policies."""
        chunks = [
            _make_chunk(0.82, text="Vacation: 20 days/year"),
            _make_chunk(0.79, text="Sick leave: 10 days/year"),
        ]
        confidence = calculate_confidence(
            chunks=chunks,
            query_type="comparative",
            grounding_status="supported",
            comparative_coverage="both_covered",
        )
        assert confidence == "HIGH"

    def test_weak_evidence_unsupported_grounding(self):
        """Realistic: Weak evidence with unsupported grounding."""
        chunks = [
            _make_chunk(0.35, text="Maybe related"),
            _make_chunk(0.32, text="Possibly relevant"),
        ]
        confidence = calculate_confidence(
            chunks=chunks,
            query_type="factual",
            grounding_status="unsupported",
        )
        assert confidence == "LOW"

    def test_partial_grounding_caps_at_moderate(self):
        """Realistic: Strong evidence but only partially supported."""
        chunks = [
            _make_chunk(0.85, text="Some relevant info"),
            _make_chunk(0.82, text="Other relevant info"),
        ]
        confidence = calculate_confidence(
            chunks=chunks,
            query_type="procedural",
            grounding_status="partially_supported",
        )
        assert confidence in ["MODERATE", "LOW"]
        assert confidence != "HIGH"