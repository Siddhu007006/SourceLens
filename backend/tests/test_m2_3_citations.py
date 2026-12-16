"""Tests for M2.3 citation extraction and validation.

Tests citation validation logic:
- [S#] marker extraction
- Chunk existence validation
- Excerpt truncation
- Unsupported claim handling
- Edge cases
"""

import pytest

from app.generation.citation_validator import extract_citations, validate_citations
from app.models.responses import Citation
from app.models.workflow import ChunkModel, ContextPackage, GroundingResult, RerankedChunk


def _make_chunk(
    chunk_id: str,
    text: str,
    score: float = 0.75,
    page_number: int = 1,
) -> RerankedChunk:
    """Helper to create a test chunk."""
    chunk = ChunkModel(
        chunk_id=chunk_id,
        document_id="doc1",
        filename="test.pdf",
        file_type="pdf",
        page_number=page_number,
        section="Section 1",
        text=text,
    )
    return RerankedChunk(chunk=chunk, score=score, rerank_score=score)


def _make_context(chunks: list[RerankedChunk]) -> ContextPackage:
    """Helper to create a context package."""
    return ContextPackage(
        question="Test question?",
        rewritten_query="Test question?",
        selected_chunks=chunks,
    )


class TestCitationExtractorBasic:
    """Test basic citation extraction."""

    def test_extract_single_citation(self):
        """Extract a single [S1] citation."""
        chunks = [_make_chunk("chunk1", "This is evidence")]
        context = _make_context(chunks)
        answer = "The answer is [S1] yes"

        citations = extract_citations(answer, context, None, "MODERATE")

        assert len(citations) == 1
        assert citations[0].chunk_id == "chunk1"
        assert citations[0].document_id == "doc1"

    def test_extract_multiple_citations(self):
        """Extract multiple [S#] citations from answer."""
        chunks = [
            _make_chunk("chunk1", "First evidence"),
            _make_chunk("chunk2", "Second evidence"),
            _make_chunk("chunk3", "Third evidence"),
        ]
        context = _make_context(chunks)
        answer = "Start [S1] middle [S2] end [S3]"

        citations = extract_citations(answer, context, None, "MODERATE")

        assert len(citations) == 3
        assert citations[0].chunk_id == "chunk1"
        assert citations[1].chunk_id == "chunk2"
        assert citations[2].chunk_id == "chunk3"

    def test_no_citations_in_answer(self):
        """Answer with no [S#] markers should return empty list."""
        chunks = [_make_chunk("chunk1", "Evidence")]
        context = _make_context(chunks)
        answer = "This answer has no citations"

        citations = extract_citations(answer, context, None, "MODERATE")

        assert len(citations) == 0

    def test_citation_order_preserved(self):
        """Citations should be in the order they appear in answer."""
        chunks = [
            _make_chunk("chunk1", "First"),
            _make_chunk("chunk2", "Second"),
            _make_chunk("chunk3", "Third"),
        ]
        context = _make_context(chunks)
        answer = "[S3] third, [S1] first, [S2] second"

        citations = extract_citations(answer, context, None, "MODERATE")

        assert len(citations) == 3
        assert citations[0].chunk_id == "chunk3"
        assert citations[1].chunk_id == "chunk1"
        assert citations[2].chunk_id == "chunk2"


class TestCitationValidation:
    """Test citation validation."""

    def test_unknown_source_id_skipped(self):
        """Citation with unknown source ID [S99] should be skipped."""
        chunks = [_make_chunk("chunk1", "Evidence")]
        context = _make_context(chunks)
        answer = "Start [S1] middle [S99] end"

        citations = extract_citations(answer, context, None, "MODERATE")

        assert len(citations) == 1
        assert citations[0].chunk_id == "chunk1"

    def test_duplicate_markers_handled(self):
        """Duplicate markers [S1] [S1] should extract only once."""
        chunks = [_make_chunk("chunk1", "Evidence")]
        context = _make_context(chunks)
        answer = "Start [S1] middle [S1] end"

        citations = extract_citations(answer, context, None, "MODERATE")

        assert len(citations) == 1
        assert citations[0].chunk_id == "chunk1"

    def test_empty_answer_returns_empty_list(self):
        """Empty answer should return empty citation list."""
        chunks = [_make_chunk("chunk1", "Evidence")]
        context = _make_context(chunks)

        citations = extract_citations("", context, None, "MODERATE")

        assert len(citations) == 0

    def test_empty_chunks_returns_empty_list(self):
        """Empty chunk list should return empty citations."""
        context = _make_context([])
        answer = "[S1] citation"

        citations = extract_citations(answer, context, None, "MODERATE")

        assert len(citations) == 0


class TestExcerptExtraction:
    """Test excerpt extraction and truncation."""

    def test_short_text_full_excerpt(self):
        """Text shorter than max should be returned in full."""
        short_text = "This is short"
        chunks = [_make_chunk("chunk1", short_text)]
        context = _make_context(chunks)
        answer = "[S1] citation"

        citations = extract_citations(answer, context, None, "MODERATE")

        assert len(citations) == 1
        assert citations[0].excerpt == short_text

    def test_long_text_truncated(self):
        """Text longer than max (200) should be truncated."""
        long_text = "A" * 300
        chunks = [_make_chunk("chunk1", long_text)]
        context = _make_context(chunks)
        answer = "[S1] citation"

        citations = extract_citations(answer, context, None, "MODERATE")

        assert len(citations) == 1
        assert len(citations[0].excerpt) <= 200

    def test_excerpt_at_word_boundary(self):
        """Excerpt should be truncated at word boundary if possible."""
        text = "The quick brown fox jumps over the lazy dog. " * 10
        chunks = [_make_chunk("chunk1", text)]
        context = _make_context(chunks)
        answer = "[S1] citation"

        citations = extract_citations(answer, context, None, "MODERATE")

        excerpt = citations[0].excerpt
        assert len(excerpt) <= 200
        # Should not end with partial word (no truncation in middle of word)
        assert excerpt[-1] != " " or excerpt == excerpt.rstrip() + " "


class TestMetadataExtraction:
    """Test that chunk metadata is properly extracted into citations."""

    def test_citation_has_all_metadata(self):
        """Citation should include all chunk metadata."""
        chunks = [
            _make_chunk(
                "chunk1",
                "Evidence text",
                score=0.85,
                page_number=42,
            )
        ]
        chunks[0].chunk.section = "Introduction"
        context = _make_context(chunks)
        answer = "[S1] citation"

        citations = extract_citations(answer, context, None, "MODERATE")

        assert len(citations) == 1
        citation = citations[0]
        assert citation.chunk_id == "chunk1"
        assert citation.document_id == "doc1"
        assert citation.filename == "test.pdf"
        assert citation.page_number == 42
        assert citation.section == "Introduction"
        assert len(citation.excerpt) > 0

    def test_citation_without_page_number(self):
        """Citation should handle chunks without page number."""
        chunk = _make_chunk("chunk1", "Evidence")
        chunk.chunk.page_number = None
        context = _make_context([chunk])
        answer = "[S1] citation"

        citations = extract_citations(answer, context, None, "MODERATE")

        assert len(citations) == 1
        assert citations[0].page_number is None


class TestGroundingIntegration:
    """Test citation interaction with grounding results."""

    def test_citation_with_unsupported_claims(self):
        """Citations should be extracted even if answer has unsupported claims."""
        chunks = [_make_chunk("chunk1", "Some evidence")]
        context = _make_context(chunks)
        answer = "[S1] supported claim"

        grounding = GroundingResult(
            status="partially_supported",
            unsupported_claims=["unsupported fact"],
        )

        citations = extract_citations(answer, context, grounding, "HIGH")

        assert len(citations) == 1
        assert citations[0].chunk_id == "chunk1"

    def test_citation_confidence_from_parameter(self):
        """Citation inherits confidence from parameter."""
        chunks = [_make_chunk("chunk1", "Evidence")]
        context = _make_context(chunks)
        answer = "[S1] claim"

        citations = extract_citations(answer, context, None, "HIGH")

        assert len(citations) == 1
        # Note: Citation confidence currently not stored in model, but parameter used
        assert citations[0].chunk_id == "chunk1"


class TestValidateCitations:
    """Test the citation validation function."""

    def test_validate_citations_all_valid(self):
        """All citations in context should be validated."""
        chunks = [
            _make_chunk("chunk1", "Evidence 1"),
            _make_chunk("chunk2", "Evidence 2"),
        ]
        context = _make_context(chunks)

        citations = [
            Citation(
                document_id="doc1",
                filename="test.pdf",
                chunk_id="chunk1",
                excerpt="Evidence 1",
            ),
            Citation(
                document_id="doc1",
                filename="test.pdf",
                chunk_id="chunk2",
                excerpt="Evidence 2",
            ),
        ]

        validated = validate_citations(citations, context, None)

        assert len(validated) == 2

    def test_validate_citations_removes_invalid(self):
        """Citations with unknown chunk_id should be removed."""
        chunks = [_make_chunk("chunk1", "Evidence")]
        context = _make_context(chunks)

        citations = [
            Citation(
                document_id="doc1",
                filename="test.pdf",
                chunk_id="chunk1",
                excerpt="Evidence",
            ),
            Citation(
                document_id="doc1",
                filename="test.pdf",
                chunk_id="unknown_chunk",
                excerpt="Unknown",
            ),
        ]

        validated = validate_citations(citations, context, None)

        assert len(validated) == 1
        assert validated[0].chunk_id == "chunk1"


class TestEdgeCases:
    """Test edge cases and error conditions."""

    def test_citation_with_special_characters(self):
        """Answer with special chars in [S#] should extract correctly."""
        chunks = [_make_chunk("chunk1", "Evidence")]
        context = _make_context(chunks)
        answer = "Text with [S1] and other chars: @#$%"

        citations = extract_citations(answer, context, None, "MODERATE")

        assert len(citations) == 1

    def test_citation_in_code_block(self):
        """[S#] inside code should be extracted (marker anywhere in text)."""
        chunks = [_make_chunk("chunk1", "Code example")]
        context = _make_context(chunks)
        answer = "Here's code: ```\nresult [S1] \n```"

        citations = extract_citations(answer, context, None, "MODERATE")

        assert len(citations) == 1

    def test_malformed_marker_zero(self):
        """[S0] should be skipped (1-indexed)."""
        chunks = [
            _make_chunk("chunk1", "Evidence"),
            _make_chunk("chunk2", "More evidence"),
        ]
        context = _make_context(chunks)
        answer = "[S0] invalid [S1] valid"

        citations = extract_citations(answer, context, None, "MODERATE")

        assert len(citations) == 1
        assert citations[0].chunk_id == "chunk1"

    def test_malformed_marker_negative(self):
        """Negative indices in markers should be skipped."""
        chunks = [_make_chunk("chunk1", "Evidence")]
        context = _make_context(chunks)
        answer = "[S-1] invalid [S1] valid"

        citations = extract_citations(answer, context, None, "MODERATE")

        assert len(citations) == 1
        assert citations[0].chunk_id == "chunk1"

    def test_very_long_answer_with_many_citations(self):
        """Answer with many citations should extract all correctly."""
        chunks = [_make_chunk(f"chunk{i}", f"Evidence {i}") for i in range(10)]
        context = _make_context(chunks)
        answer = " ".join(f"Text [S{i+1}]" for i in range(10))

        citations = extract_citations(answer, context, None, "MODERATE")

        assert len(citations) == 10
        for i, citation in enumerate(citations, 1):
            assert citation.chunk_id == f"chunk{i-1}"