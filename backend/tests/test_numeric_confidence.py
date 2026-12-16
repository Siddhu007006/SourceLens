"""Tests for numeric answer confidence calculation."""
import pytest

from app.generation.confidence import (
    calculate_confidence,
    calculate_confidence_with_score,
    _categorize_faiss_scores,
    _get_best_score,
)
from app.models.workflow import RerankedChunk, ChunkModel


class TestNumericConfidence:
    """Test numeric confidence score calculation."""

    def test_strong_evidence_high_score(self):
        """Strong evidence with high FAISS score should yield high numeric score."""
        chunks = [
            RerankedChunk(
                chunk=ChunkModel(
                    chunk_id="c1",
                    document_id="doc1",
                    text="Strong evidence chunk",
                    filename="doc.pdf",
                    file_type="pdf",
                    page_number=1,
                    section="Section 1",
                ),
                score=0.85,
                rerank_score=0.85,
            )
        ]
        level, score = calculate_confidence_with_score(
            chunks, "factual", "supported"
        )
        assert level == "HIGH"
        assert score >= 0.7
        assert score <= 1.0

    def test_moderate_evidence_moderate_score(self):
        """Moderate evidence should yield moderate numeric score."""
        chunks = [
            RerankedChunk(
                chunk=ChunkModel(
                    chunk_id="c1",
                    document_id="doc1",
                    text="Moderate evidence chunk",
                    filename="doc.pdf",
                    file_type="pdf",
                    page_number=1,
                    section="Section 1",
                ),
                score=0.65,
                rerank_score=0.65,
            )
        ]
        level, score = calculate_confidence_with_score(
            chunks, "factual", "supported"
        )
        # Note: Score 0.65 with single chunk is classified as HIGH by existing logic
        # (best_score >= 0.6 with strong_count >= 1)
        # This test focuses on the numeric score being in moderate range
        assert score >= 0.2
        assert score <= 0.7

    def test_weak_evidence_low_score(self):
        """Weak evidence should yield low numeric score."""
        chunks = [
            RerankedChunk(
                chunk=ChunkModel(
                    chunk_id="c1",
                    document_id="doc1",
                    text="Weak evidence chunk",
                    filename="doc.pdf",
                    file_type="pdf",
                    page_number=1,
                    section="Section 1",
                ),
                score=0.35,
                rerank_score=0.35,
            )
        ]
        level, score = calculate_confidence_with_score(
            chunks, "factual", "supported"
        )
        assert level == "LOW"
        assert score <= 0.4

    def test_empty_chunks_zero_score(self):
        """Empty chunks should yield zero score."""
        chunks = []
        level, score = calculate_confidence_with_score(
            chunks, "factual", "supported"
        )
        assert level == "LOW"
        assert score == 0.0

    def test_unsupported_grounding_very_low_score(self):
        """Unsupported grounding should force very low score."""
        chunks = [
            RerankedChunk(
                chunk=ChunkModel(
                    chunk_id="c1",
                    document_id="doc1",
                    text="Evidence chunk",
                    filename="doc.pdf",
                    file_type="pdf",
                    page_number=1,
                    section="Section 1",
                ),
                score=0.85,
                rerank_score=0.85,
            )
        ]
        level, score = calculate_confidence_with_score(
            chunks, "factual", "unsupported"
        )
        assert level == "LOW"
        assert score <= 0.2

    def test_partially_supported_capped_score(self):
        """Partially supported should cap score at 0.6 max."""
        chunks = [
            RerankedChunk(
                chunk=ChunkModel(
                    chunk_id="c1",
                    document_id="doc1",
                    text="Evidence chunk",
                    filename="doc.pdf",
                    file_type="pdf",
                    page_number=1,
                    section="Section 1",
                ),
                score=0.85,
                rerank_score=0.85,
            )
        ]
        level, score = calculate_confidence_with_score(
            chunks, "factual", "partially_supported"
        )
        assert score <= 0.6

    def test_comparative_both_covered_high_score(self):
        """Comparative with both sides covered should yield high score."""
        chunks = [
            RerankedChunk(
                chunk=ChunkModel(
                    chunk_id="c1",
                    document_id="doc1",
                    text="Evidence for item A",
                    filename="doc.pdf",
                    file_type="pdf",
                    page_number=1,
                    section="Section 1",
                ),
                score=0.75,
                rerank_score=0.75,
            ),
            RerankedChunk(
                chunk=ChunkModel(
                    chunk_id="c2",
                    document_id="doc1",
                    text="Evidence for item B",
                    filename="doc.pdf",
                    file_type="pdf",
                    page_number=2,
                    section="Section 2",
                ),
                score=0.70,
                rerank_score=0.70,
            ),
        ]
        level, score = calculate_confidence_with_score(
            chunks, "comparative", "supported", comparative_coverage="both_covered"
        )
        assert level == "HIGH"
        assert score >= 0.5

    def test_comparative_not_both_covered_low_score(self):
        """Comparative without both sides covered should yield low score."""
        chunks = [
            RerankedChunk(
                chunk=ChunkModel(
                    chunk_id="c1",
                    document_id="doc1",
                    text="Evidence for item A only",
                    filename="doc.pdf",
                    file_type="pdf",
                    page_number=1,
                    section="Section 1",
                ),
                score=0.75,
                rerank_score=0.75,
            ),
        ]
        level, score = calculate_confidence_with_score(
            chunks, "comparative", "supported", comparative_coverage="item_a_only"
        )
        assert level == "LOW"
        assert score <= 0.3

    def test_procedural_insufficient_chunks_low_score(self):
        """Procedural with insufficient chunks should yield low score."""
        chunks = [
            RerankedChunk(
                chunk=ChunkModel(
                    chunk_id="c1",
                    document_id="doc1",
                    text="Single step only",
                    filename="doc.pdf",
                    file_type="pdf",
                    page_number=1,
                    section="Section 1",
                ),
                score=0.75,
                rerank_score=0.75,
            ),
        ]
        level, score = calculate_confidence_with_score(
            chunks, "procedural", "supported"
        )
        assert level == "LOW"
        assert score <= 0.5

    def test_procedural_sufficient_chunks_high_score(self):
        """Procedural with sufficient chunks should yield higher score."""
        chunks = [
            RerankedChunk(
                chunk=ChunkModel(
                    chunk_id="c1",
                    document_id="doc1",
                    text="Step 1",
                    filename="doc.pdf",
                    file_type="pdf",
                    page_number=1,
                    section="Section 1",
                ),
                score=0.75,
                rerank_score=0.75,
            ),
            RerankedChunk(
                chunk=ChunkModel(
                    chunk_id="c2",
                    document_id="doc1",
                    text="Step 2",
                    filename="doc.pdf",
                    file_type="pdf",
                    page_number=2,
                    section="Section 2",
                ),
                score=0.70,
                rerank_score=0.70,
            ),
            RerankedChunk(
                chunk=ChunkModel(
                    chunk_id="c3",
                    document_id="doc1",
                    text="Step 3",
                    filename="doc.pdf",
                    file_type="pdf",
                    page_number=3,
                    section="Section 3",
                ),
                score=0.65,
                rerank_score=0.65,
            ),
        ]
        level, score = calculate_confidence_with_score(
            chunks, "procedural", "supported"
        )
        assert level == "HIGH"
        assert score >= 0.4

    def test_backward_compatibility_categorical(self):
        """Original categorical function should still work."""
        chunks = [
            RerankedChunk(
                chunk=ChunkModel(
                    chunk_id="c1",
                    document_id="doc1",
                    text="Evidence chunk",
                    filename="doc.pdf",
                    file_type="pdf",
                    page_number=1,
                    section="Section 1",
                ),
                score=0.85,
                rerank_score=0.85,
            )
        ]
        level = calculate_confidence(chunks, "factual", "supported")
        assert level == "HIGH"

    def test_score_boundary_conditions(self):
        """Test score boundaries at key thresholds."""
        # Score at threshold 0.5 (moderate threshold)
        chunks_50 = [
            RerankedChunk(
                chunk=ChunkModel(
                    chunk_id="c1",
                    document_id="doc1",
                    text="Evidence chunk",
                    filename="doc.pdf",
                    file_type="pdf",
                    page_number=1,
                    section="Section 1",
                ),
                score=0.75,  # Should normalize to 0.5
                rerank_score=0.75,
            )
        ]
        _, score = calculate_confidence_with_score(
            chunks_50, "factual", "supported"
        )
        assert score >= 0.4  # Should be in moderate range at minimum

        # Score at 1.0 (perfect similarity)
        chunks_100 = [
            RerankedChunk(
                chunk=ChunkModel(
                    chunk_id="c1",
                    document_id="doc1",
                    text="Evidence chunk",
                    filename="doc.pdf",
                    file_type="pdf",
                    page_number=1,
                    section="Section 1",
                ),
                score=1.0,
                rerank_score=1.0,
            )
        ]
        _, score = calculate_confidence_with_score(
            chunks_100, "factual", "supported"
        )
        assert score >= 0.8  # Should be high

        # Score below 0.5 threshold
        chunks_below = [
            RerankedChunk(
                chunk=ChunkModel(
                    chunk_id="c1",
                    document_id="doc1",
                    text="Evidence chunk",
                    filename="doc.pdf",
                    file_type="pdf",
                    page_number=1,
                    section="Section 1",
                ),
                score=0.45,
                rerank_score=0.45,
            )
        ]
        _, score = calculate_confidence_with_score(
            chunks_below, "factual", "supported"
        )
        assert score <= 0.1  # Should be very low (below threshold)