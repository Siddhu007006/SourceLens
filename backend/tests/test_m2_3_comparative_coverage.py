"""Comparative coverage regression tests.

Tests for the corrected comparative confidence logic that validates
both comparison items have evidence before allowing HIGH confidence.
"""

import pytest

from app.generation.confidence import calculate_confidence
from app.models.workflow import ChunkModel, RerankedChunk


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


class TestComparativeCoverageFix:
    """Tests for the comparative coverage bug fix."""

    def test_three_chunks_item_a_only_forces_low(self):
        """Three high-scoring chunks about Item A, no Item B evidence → LOW."""
        chunks = [
            _make_chunk("ch1", "Item A property X", score=0.92),
            _make_chunk("ch2", "Item A property Y", score=0.88),
            _make_chunk("ch3", "More about Item A", score=0.85),
        ]
        confidence = calculate_confidence(
            chunks, "comparative", "supported", comparative_coverage="item_a_only"
        )
        assert confidence == "LOW"

    def test_two_chunks_item_a_only_forces_low(self):
        """Two chunks about Item A, no Item B evidence → LOW."""
        chunks = [
            _make_chunk("ch1", "Item A detail", score=0.90),
            _make_chunk("ch2", "More Item A", score=0.85),
        ]
        confidence = calculate_confidence(
            chunks, "comparative", "supported", comparative_coverage="item_a_only"
        )
        assert confidence == "LOW"

    def test_evidence_for_b_not_a_forces_low(self):
        """Evidence for Item B but none for Item A → LOW."""
        chunks = [
            _make_chunk("ch1", "Item B property", score=0.90),
            _make_chunk("ch2", "More Item B", score=0.85),
        ]
        confidence = calculate_confidence(
            chunks, "comparative", "supported", comparative_coverage="item_b_only"
        )
        assert confidence == "LOW"

    def test_both_items_strong_evidence_high(self):
        """Evidence for both items, strong scores and supported grounding → HIGH."""
        chunks = [
            _make_chunk("ch1", "Item A property", score=0.88),
            _make_chunk("ch2", "Item B property", score=0.85),
        ]
        confidence = calculate_confidence(
            chunks, "comparative", "supported", comparative_coverage="both_covered"
        )
        assert confidence == "HIGH"

    def test_both_items_moderate_scores_moderate(self):
        """Evidence for both items with moderate scores → MODERATE."""
        chunks = [
            _make_chunk("ch1", "Item A detail", score=0.55),
            _make_chunk("ch2", "Item B detail", score=0.52),
        ]
        confidence = calculate_confidence(
            chunks, "comparative", "supported", comparative_coverage="both_covered"
        )
        assert confidence == "MODERATE"

    def test_both_items_partial_grounding_caps_at_moderate(self):
        """Evidence for both items with partially supported grounding → at most MODERATE."""
        chunks = [
            _make_chunk("ch1", "Item A", score=0.90),
            _make_chunk("ch2", "Item B", score=0.88),
        ]
        confidence = calculate_confidence(
            chunks, "comparative", "partially_supported", comparative_coverage="both_covered"
        )
        assert confidence in ["MODERATE", "LOW"]
        assert confidence != "HIGH"

    def test_both_items_unsupported_grounding_forces_low(self):
        """Evidence for both items with unsupported grounding → LOW."""
        chunks = [
            _make_chunk("ch1", "Item A", score=0.95),
            _make_chunk("ch2", "Item B", score=0.92),
            _make_chunk("ch3", "More evidence", score=0.88),
        ]
        confidence = calculate_confidence(
            chunks, "comparative", "unsupported", comparative_coverage="both_covered"
        )
        assert confidence == "LOW"

    def test_unidentifiable_items_forces_low(self):
        """Unidentifiable comparison items → LOW."""
        chunks = [
            _make_chunk("ch1", "Some text", score=0.90),
            _make_chunk("ch2", "More text", score=0.85),
        ]
        confidence = calculate_confidence(
            chunks, "comparative", "supported", comparative_coverage="unidentifiable"
        )
        assert confidence == "LOW"

    def test_coverage_assessment_not_performed_forces_low(self):
        """Coverage assessment returning None → LOW (fail closed)."""
        chunks = [
            _make_chunk("ch1", "Text", score=0.90),
            _make_chunk("ch2", "More", score=0.85),
        ]
        confidence = calculate_confidence(
            chunks, "comparative", "supported", comparative_coverage=None
        )
        assert confidence == "LOW"

    def test_neither_item_covered_forces_low(self):
        """No evidence for either item → LOW."""
        chunks = [
            _make_chunk("ch1", "Unrelated text", score=0.70),
        ]
        confidence = calculate_confidence(
            chunks, "comparative", "supported", comparative_coverage="neither"
        )
        assert confidence == "LOW"

    def test_both_covered_weak_evidence_still_low(self):
        """Both items covered but weak evidence (scores < 0.4) → LOW."""
        chunks = [
            _make_chunk("ch1", "Item A", score=0.35),
            _make_chunk("ch2", "Item B", score=0.32),
        ]
        confidence = calculate_confidence(
            chunks, "comparative", "supported", comparative_coverage="both_covered"
        )
        assert confidence == "LOW"


class TestComparativeBackwardCompatibility:
    """Ensure non-comparative queries still work correctly."""

    def test_factual_unaffected_by_coverage_fix(self):
        """Factual queries should not be affected by comparative coverage logic."""
        chunks = [_make_chunk("ch1", "Fact", score=0.92)]
        confidence = calculate_confidence(
            chunks, "factual", "supported", comparative_coverage=None
        )
        assert confidence == "HIGH"

    def test_procedural_unaffected_by_coverage_fix(self):
        """Procedural queries should not be affected by comparative coverage logic."""
        chunks = [
            _make_chunk("ch1", "Step 1", score=0.78),
            _make_chunk("ch2", "Step 2", score=0.75),
            _make_chunk("ch3", "Step 3", score=0.72),
        ]
        confidence = calculate_confidence(
            chunks, "procedural", "supported", comparative_coverage=None
        )
        assert confidence == "HIGH"