"""M3.4 Response Transparency Tests.

Tests for transparency panel including:
  - Detailed chunk information
  - Retrieval scores
  - Rerank scores
  - Citation mapping
  - Stage separation (retrieved, reranked, selected, cited)
"""
import pytest

from app.generation.transparency_builder import build_transparency_panel
from app.models.workflow import ChunkModel, RetrievedCandidate, RerankedChunk
from app.models.responses import Citation


class TestTransparencyPanelConstruction:
    """Test building transparency panels from retrieval outputs."""

    def test_build_panel_all_stages(self):
        """Build complete transparency panel with all stages."""
        # Create mock chunks
        chunk1 = ChunkModel(
            chunk_id="chunk-1",
            document_id="doc-1",
            filename="test.pdf",
            file_type="pdf",
            text="Annual leave policy provides 15 days.",
            page_number=1,
            section="Leave Policy",
            metadata={}
        )

        chunk2 = ChunkModel(
            chunk_id="chunk-2",
            document_id="doc-1",
            filename="test.pdf",
            file_type="pdf",
            text="Sick leave policy provides 10 days.",
            page_number=2,
            section="Sick Leave",
            metadata={}
        )

        # Retrieved candidates
        retrieved = [
            RetrievedCandidate(chunk=chunk1, score=0.85),
            RetrievedCandidate(chunk=chunk2, score=0.75),
        ]

        # Reranked chunks
        reranked = [
            RerankedChunk(chunk=chunk1, score=0.85, rerank_score=0.92),
            RerankedChunk(chunk=chunk2, score=0.75, rerank_score=0.78),
        ]

        # Selected chunks
        selected = [
            RerankedChunk(chunk=chunk1, score=0.85, rerank_score=0.92),
        ]

        # Answer with citation
        answer = "The annual leave policy provides 15 days [S1]."

        # Citations
        citations = [
            Citation(
                document_id="doc-1",
                filename="test.pdf",
                chunk_id="chunk-1",
                excerpt="Annual leave policy provides 15 days.",
                page_number=1,
                section="Leave Policy",
            )
        ]

        panel = build_transparency_panel(retrieved, reranked, selected, answer, citations)

        # Verify all stages populated
        assert len(panel.retrieved_chunks) == 2
        assert len(panel.reranked_chunks) == 2
        assert len(panel.selected_chunks) == 1
        assert len(panel.cited_chunks) == 1

    def test_chunk_transparency_includes_scores(self):
        """Chunk transparency includes retrieval and rerank scores."""
        chunk = ChunkModel(
            chunk_id="chunk-1",
            document_id="doc-1",
            filename="test.pdf",
            file_type="pdf",
            text="Test content",
            metadata={}
        )

        retrieved = [RetrievedCandidate(chunk=chunk, score=0.8765)]
        reranked = [RerankedChunk(chunk=chunk, score=0.8765, rerank_score=0.9123)]
        selected = [RerankedChunk(chunk=chunk, score=0.8765, rerank_score=0.9123)]

        panel = build_transparency_panel(retrieved, reranked, selected, "Answer [S1]", [
            Citation(
                document_id="doc-1",
                filename="test.pdf",
                chunk_id="chunk-1",
                excerpt="Test content"
            )
        ])

        # Check retrieved chunk
        retrieved_chunk = panel.retrieved_chunks[0]
        assert retrieved_chunk.retrieval_score == 0.8765
        assert retrieved_chunk.rerank_score is None  # Not reranked yet

        # Check reranked chunk
        reranked_chunk = panel.reranked_chunks[0]
        assert reranked_chunk.retrieval_score == 0.8765
        assert reranked_chunk.rerank_score == 0.9123


class TestCitationMapping:
    """Test citation marker mapping to chunks."""

    def test_cited_chunks_marked_correctly(self):
        """Chunks used in answer are marked as cited."""
        chunk1 = ChunkModel(
            chunk_id="chunk-1", document_id="doc-1", filename="test.pdf",
            file_type="pdf", text="Content 1", metadata={}
        )
        chunk2 = ChunkModel(
            chunk_id="chunk-2", document_id="doc-1", filename="test.pdf",
            file_type="pdf", text="Content 2", metadata={}
        )

        retrieved = [
            RetrievedCandidate(chunk=chunk1, score=0.9),
            RetrievedCandidate(chunk=chunk2, score=0.8),
        ]
        reranked = [
            RerankedChunk(chunk=chunk1, score=0.9, rerank_score=0.95),
            RerankedChunk(chunk=chunk2, score=0.8, rerank_score=0.85),
        ]
        selected = reranked

        answer = "Based on the evidence [S1], we can conclude..."
        citations = [
            Citation(
                document_id="doc-1", filename="test.pdf",
                chunk_id="chunk-1", excerpt="Content 1"
            )
        ]

        panel = build_transparency_panel(retrieved, reranked, selected, answer, citations)

        # Chunk 1 cited, chunk 2 not cited
        assert panel.selected_chunks[0].was_cited is True
        assert panel.selected_chunks[1].was_cited is False

        # Only chunk 1 in cited_chunks
        assert len(panel.cited_chunks) == 1
        assert panel.cited_chunks[0].chunk_id == "chunk-1"

    def test_citation_markers_extracted(self):
        """Citation markers like S1, S2 are extracted correctly."""
        chunk1 = ChunkModel(
            chunk_id="chunk-1", document_id="doc-1", filename="test.pdf",
            file_type="pdf", text="First content", metadata={}
        )
        chunk2 = ChunkModel(
            chunk_id="chunk-2", document_id="doc-1", filename="test.pdf",
            file_type="pdf", text="Second content", metadata={}
        )

        selected = [
            RerankedChunk(chunk=chunk1, score=0.9, rerank_score=0.95),
            RerankedChunk(chunk=chunk2, score=0.8, rerank_score=0.85),
        ]

        answer = "First point [S1] and second point [S2]."
        citations = [
            Citation(document_id="doc-1", filename="test.pdf", chunk_id="chunk-1", excerpt="First"),
            Citation(document_id="doc-1", filename="test.pdf", chunk_id="chunk-2", excerpt="Second"),
        ]

        panel = build_transparency_panel([], [], selected, answer, citations)

        # Verify markers
        assert "S1" in panel.cited_chunks[0].citation_markers
        assert "S2" in panel.cited_chunks[1].citation_markers

    def test_grouped_citations_handled(self):
        """Grouped citations like [S1, S3] are handled correctly."""
        chunks = [
            ChunkModel(chunk_id=f"chunk-{i}", document_id="doc-1", filename="test.pdf",
                  file_type="pdf", text=f"Content {i}", metadata={})
            for i in range(1, 4)
        ]

        selected = [
            RerankedChunk(chunk=chunks[i], score=0.9, rerank_score=0.95)
            for i in range(3)
        ]

        answer = "Multiple sources [S1, S3] support this claim."
        citations = [
            Citation(document_id="doc-1", filename="test.pdf", chunk_id="chunk-1", excerpt="Content 1"),
            Citation(document_id="doc-1", filename="test.pdf", chunk_id="chunk-3", excerpt="Content 3"),
        ]

        panel = build_transparency_panel([], [], selected, answer, citations)

        # Both S1 and S3 should be cited
        cited_ids = {c.chunk_id for c in panel.cited_chunks}
        assert "chunk-1" in cited_ids
        assert "chunk-3" in cited_ids
        assert "chunk-2" not in cited_ids  # S2 not cited


class TestStageProgression:
    """Test progression through retrieval stages."""

    def test_retrieved_to_reranked_filtering(self):
        """Reranking filters out low-scoring candidates."""
        chunks = [
            ChunkModel(chunk_id=f"chunk-{i}", document_id="doc-1", filename="test.pdf",
                  file_type="pdf", text=f"Content {i}", metadata={})
            for i in range(5)
        ]

        # 5 retrieved candidates
        retrieved = [
            RetrievedCandidate(chunk=chunks[i], score=0.9 - i*0.1)
            for i in range(5)
        ]

        # Only top 3 reranked
        reranked = [
            RerankedChunk(chunk=chunks[i], score=0.9 - i*0.1, rerank_score=0.95 - i*0.05)
            for i in range(3)
        ]

        selected = reranked[:2]  # Only top 2 selected

        panel = build_transparency_panel(retrieved, reranked, selected, "Answer", [])

        assert len(panel.retrieved_chunks) == 5
        assert len(panel.reranked_chunks) == 3
        assert len(panel.selected_chunks) == 2
        assert len(panel.cited_chunks) == 0  # No citations in answer

    def test_empty_stages_handled(self):
        """Empty stages don't cause errors."""
        panel = build_transparency_panel([], [], [], "Answer with no citations", [])

        assert panel.retrieved_chunks == []
        assert panel.reranked_chunks == []
        assert panel.selected_chunks == []
        assert panel.cited_chunks == []


class TestScoreRounding:
    """Test score rounding and precision."""

    def test_scores_rounded_to_4_decimals(self):
        """Scores are rounded to 4 decimal places."""
        chunk = ChunkModel(
            chunk_id="chunk-1", document_id="doc-1", filename="test.pdf",
            file_type="pdf", text="Content", metadata={}
        )

        retrieved = [RetrievedCandidate(chunk=chunk, score=0.876543210)]
        reranked = [RerankedChunk(chunk=chunk, score=0.876543210, rerank_score=0.912345678)]

        panel = build_transparency_panel(retrieved, reranked, [], "Answer", [])

        # Check rounding
        assert panel.retrieved_chunks[0].retrieval_score == 0.8765
        assert panel.reranked_chunks[0].retrieval_score == 0.8765
        assert panel.reranked_chunks[0].rerank_score == 0.9123


class TestFullTextInclusion:
    """Test full chunk text is included in transparency."""

    def test_full_text_not_truncated(self):
        """Full chunk text is included, not excerpts."""
        long_text = "This is a long chunk of text. " * 20  # 600+ chars

        chunk = ChunkModel(
            chunk_id="chunk-1", document_id="doc-1", filename="test.pdf",
            file_type="pdf", text=long_text, metadata={}
        )

        retrieved = [RetrievedCandidate(chunk=chunk, score=0.9)]

        panel = build_transparency_panel(retrieved, [], [], "Answer", [])

        # Full text preserved
        assert panel.retrieved_chunks[0].text == long_text
        assert len(panel.retrieved_chunks[0].text) > 500

    def test_metadata_preserved(self):
        """Document metadata (page, section) is preserved."""
        chunk = ChunkModel(
            chunk_id="chunk-1", document_id="doc-1", filename="HR_Policy.pdf",
            file_type="pdf", text="Content", page_number=42, section="Leave Policy",
            metadata={}
        )

        retrieved = [RetrievedCandidate(chunk=chunk, score=0.9)]

        panel = build_transparency_panel(retrieved, [], [], "Answer", [])

        trans_chunk = panel.retrieved_chunks[0]
        assert trans_chunk.document_name == "HR_Policy.pdf"
        assert trans_chunk.page_number == 42
        assert trans_chunk.section == "Leave Policy"



class TestRetrievalRanks:
    """Test retrieval and reranking rank preservation."""

    def test_retrieval_ranks_preserved(self):
        """Retrieval ranks correspond to initial vector search order."""
        chunks = [
            ChunkModel(chunk_id=f"chunk-{i}", document_id="doc-1", filename="test.pdf",
                      file_type="pdf", text=f"Content {i}", metadata={})
            for i in range(3)
        ]

        # Retrieved in score order (highest first)
        retrieved = [
            RetrievedCandidate(chunk=chunks[0], score=0.95),
            RetrievedCandidate(chunk=chunks[1], score=0.85),
            RetrievedCandidate(chunk=chunks[2], score=0.75),
        ]

        panel = build_transparency_panel(retrieved, [], [], "Answer", [])

        # Verify order preserved
        assert panel.retrieved_chunks[0].chunk_id == "chunk-0"
        assert panel.retrieved_chunks[1].chunk_id == "chunk-1"
        assert panel.retrieved_chunks[2].chunk_id == "chunk-2"

        # Verify scores match
        assert panel.retrieved_chunks[0].retrieval_score == 0.95
        assert panel.retrieved_chunks[1].retrieval_score == 0.85
        assert panel.retrieved_chunks[2].retrieval_score == 0.75

    def test_rerank_order_different_from_retrieval(self):
        """Reranking can change the order from initial retrieval."""
        chunks = [
            ChunkModel(chunk_id=f"chunk-{i}", document_id="doc-1", filename="test.pdf",
                      file_type="pdf", text=f"Content {i}", metadata={})
            for i in range(3)
        ]

        retrieved = [
            RetrievedCandidate(chunk=chunks[0], score=0.95),
            RetrievedCandidate(chunk=chunks[1], score=0.85),
            RetrievedCandidate(chunk=chunks[2], score=0.75),
        ]

        # Reranking reorders: chunk-2 becomes most relevant
        reranked = [
            RerankedChunk(chunk=chunks[2], score=0.75, rerank_score=0.98),
            RerankedChunk(chunk=chunks[0], score=0.95, rerank_score=0.90),
            RerankedChunk(chunk=chunks[1], score=0.85, rerank_score=0.80),
        ]

        panel = build_transparency_panel(retrieved, reranked, [], "Answer", [])

        # Retrieved order preserved
        assert panel.retrieved_chunks[0].chunk_id == "chunk-0"

        # Reranked in new order
        assert panel.reranked_chunks[0].chunk_id == "chunk-2"
        assert panel.reranked_chunks[0].rerank_score == 0.98


class TestInvalidCitations:
    """Test handling of invalid citation markers."""

    def test_invalid_citation_index_ignored(self):
        """Citation markers beyond selected chunks are ignored."""
        chunk = ChunkModel(
            chunk_id="chunk-1", document_id="doc-1", filename="test.pdf",
            file_type="pdf", text="Content", metadata={}
        )

        selected = [RerankedChunk(chunk=chunk, score=0.9, rerank_score=0.95)]

        # Invalid [S2] when only 1 chunk selected
        answer = "Content [S1] and invalid [S2]."
        citations = [
            Citation(document_id="doc-1", filename="test.pdf", chunk_id="chunk-1", excerpt="Content")
        ]

        panel = build_transparency_panel([], [], selected, answer, citations)

        # Only valid S1 marker included
        assert "S1" in panel.cited_chunks[0].citation_markers
        assert len(panel.cited_chunks[0].citation_markers) == 1

    def test_malformed_citation_markers_ignored(self):
        """Malformed citation markers don't cause errors."""
        chunk = ChunkModel(
            chunk_id="chunk-1", document_id="doc-1", filename="test.pdf",
            file_type="pdf", text="Content", metadata={}
        )

        selected = [RerankedChunk(chunk=chunk, score=0.9, rerank_score=0.95)]

        # Various malformed markers
        answer = "Content [S1] and [S] and [1] and [SA]."
        citations = [
            Citation(document_id="doc-1", filename="test.pdf", chunk_id="chunk-1", excerpt="Content")
        ]

        # Should not raise exception
        panel = build_transparency_panel([], [], selected, answer, citations)

        assert "S1" in panel.cited_chunks[0].citation_markers


class TestRetrievedButUncitedChunks:
    """Test chunks retrieved but not cited in answer."""

    def test_retrieved_not_cited_marked_correctly(self):
        """Chunks retrieved but not cited have was_cited=False."""
        chunks = [
            ChunkModel(chunk_id=f"chunk-{i}", document_id="doc-1", filename="test.pdf",
                      file_type="pdf", text=f"Content {i}", metadata={})
            for i in range(3)
        ]

        selected = [
            RerankedChunk(chunk=chunks[i], score=0.9, rerank_score=0.95)
            for i in range(3)
        ]

        # Only chunk-0 cited
        answer = "Based on evidence [S1]."
        citations = [
            Citation(document_id="doc-1", filename="test.pdf", chunk_id="chunk-0", excerpt="Content 0")
        ]

        panel = build_transparency_panel([], [], selected, answer, citations)

        # Chunk 0 cited
        assert panel.selected_chunks[0].was_cited is True
        assert panel.selected_chunks[0].chunk_id == "chunk-0"

        # Chunks 1 and 2 not cited
        assert panel.selected_chunks[1].was_cited is False
        assert panel.selected_chunks[2].was_cited is False

        # Only chunk 0 in cited_chunks
        assert len(panel.cited_chunks) == 1
        assert panel.cited_chunks[0].chunk_id == "chunk-0"


class TestInsufficientEvidenceScenarios:
    """Test transparency for insufficient evidence cases."""

    def test_no_retrieved_documents(self):
        """Transparency handles empty retrieval results."""
        panel = build_transparency_panel([], [], [], "I don't have enough information.", [])

        assert panel.retrieved_chunks == []
        assert panel.reranked_chunks == []
        assert panel.selected_chunks == []
        assert panel.cited_chunks == []

    def test_retrieved_but_none_selected(self):
        """Retrieval succeeded but context filtering rejected all."""
        chunks = [
            ChunkModel(chunk_id=f"chunk-{i}", document_id="doc-1", filename="test.pdf",
                      file_type="pdf", text=f"Low relevance content {i}", metadata={})
            for i in range(3)
        ]

        retrieved = [
            RetrievedCandidate(chunk=chunks[i], score=0.3 + i*0.05)
            for i in range(3)
        ]

        # All filtered out
        reranked = []
        selected = []

        panel = build_transparency_panel(retrieved, reranked, selected, "Insufficient information.", [])

        # Retrieved populated but nothing selected
        assert len(panel.retrieved_chunks) == 3
        assert len(panel.reranked_chunks) == 0
        assert len(panel.selected_chunks) == 0
        assert len(panel.cited_chunks) == 0

    def test_selected_but_not_cited(self):
        """Chunks selected but answer abstained."""
        chunk = ChunkModel(
            chunk_id="chunk-1", document_id="doc-1", filename="test.pdf",
            file_type="pdf", text="Content", metadata={}
        )

        selected = [RerankedChunk(chunk=chunk, score=0.5, rerank_score=0.6)]

        # Abstention answer with no citations
        answer = "I cannot answer this question based on the provided documents."

        panel = build_transparency_panel([], [], selected, answer, [])

        # Chunk selected but not cited
        assert len(panel.selected_chunks) == 1
        assert panel.selected_chunks[0].was_cited is False
        assert len(panel.cited_chunks) == 0


class TestDuplicateCitations:
    """Test handling of duplicate citation markers."""

    def test_repeated_citation_marker(self):
        """Same citation marker used multiple times."""
        chunk = ChunkModel(
            chunk_id="chunk-1", document_id="doc-1", filename="test.pdf",
            file_type="pdf", text="Important content", metadata={}
        )

        selected = [RerankedChunk(chunk=chunk, score=0.9, rerank_score=0.95)]

        # S1 cited three times
        answer = "First point [S1]. Second point [S1]. Third point [S1]."
        citations = [
            Citation(document_id="doc-1", filename="test.pdf", chunk_id="chunk-1", excerpt="Important content")
        ]

        panel = build_transparency_panel([], [], selected, answer, citations)

        # All three S1 markers should be recorded
        assert len(panel.cited_chunks[0].citation_markers) == 3
        assert panel.cited_chunks[0].citation_markers.count("S1") == 3


class TestScoreIntegrity:
    """Test score preservation and accuracy."""

    def test_cosine_similarity_range(self):
        """Retrieval scores are cosine similarity (0-1 range)."""
        chunk = ChunkModel(
            chunk_id="chunk-1", document_id="doc-1", filename="test.pdf",
            file_type="pdf", text="Content", metadata={}
        )

        # Valid cosine similarity scores
        retrieved = [
            RetrievedCandidate(chunk=chunk, score=0.0),
            RetrievedCandidate(chunk=chunk, score=0.5),
            RetrievedCandidate(chunk=chunk, score=1.0),
        ]

        panel = build_transparency_panel(retrieved, [], [], "Answer", [])

        # All scores preserved correctly
        assert panel.retrieved_chunks[0].retrieval_score == 0.0
        assert panel.retrieved_chunks[1].retrieval_score == 0.5
        assert panel.retrieved_chunks[2].retrieval_score == 1.0

    def test_no_fabricated_rerank_scores(self):
        """Rerank scores are None when reranking not performed."""
        chunk = ChunkModel(
            chunk_id="chunk-1", document_id="doc-1", filename="test.pdf",
            file_type="pdf", text="Content", metadata={}
        )

        # Only retrieval, no reranking
        retrieved = [RetrievedCandidate(chunk=chunk, score=0.85)]

        panel = build_transparency_panel(retrieved, [], [], "Answer", [])

        # Rerank score should be None
        assert panel.retrieved_chunks[0].rerank_score is None

    def test_actual_rerank_scores_preserved(self):
        """When reranking is performed, actual scores are preserved."""
        chunk = ChunkModel(
            chunk_id="chunk-1", document_id="doc-1", filename="test.pdf",
            file_type="pdf", text="Content", metadata={}
        )

        reranked = [RerankedChunk(chunk=chunk, score=0.85, rerank_score=0.92)]

        panel = build_transparency_panel([], reranked, [], "Answer", [])

        # Both scores preserved
        assert panel.reranked_chunks[0].retrieval_score == 0.85
        assert panel.reranked_chunks[0].rerank_score == 0.92


class TestSourceMetadataConsistency:
    """Test source metadata consistency across stages."""

    def test_metadata_consistent_across_stages(self):
        """Document metadata stays consistent through pipeline."""
        chunk = ChunkModel(
            chunk_id="chunk-1",
            document_id="doc-123",
            filename="HR_Policy_2024.pdf",
            file_type="pdf",
            text="Content",
            page_number=42,
            section="Leave Policy Section 3.2",
            metadata={}
        )

        retrieved = [RetrievedCandidate(chunk=chunk, score=0.9)]
        reranked = [RerankedChunk(chunk=chunk, score=0.9, rerank_score=0.95)]
        selected = [RerankedChunk(chunk=chunk, score=0.9, rerank_score=0.95)]

        citations = [
            Citation(
                document_id="doc-123",
                filename="HR_Policy_2024.pdf",
                chunk_id="chunk-1",
                excerpt="Content",
                page_number=42,
                section="Leave Policy Section 3.2"
            )
        ]

        panel = build_transparency_panel(retrieved, reranked, selected, "Answer [S1].", citations)

        # Check all stages have consistent metadata
        for stage_chunks in [panel.retrieved_chunks, panel.reranked_chunks,
                            panel.selected_chunks, panel.cited_chunks]:
            assert stage_chunks[0].document_id == "doc-123"
            assert stage_chunks[0].document_name == "HR_Policy_2024.pdf"
            assert stage_chunks[0].page_number == 42
            assert stage_chunks[0].section == "Leave Policy Section 3.2"
            assert stage_chunks[0].chunk_id == "chunk-1"


class TestClarificationTransparency:
    """Test transparency for clarification responses."""

    def test_clarification_response_no_retrieval(self):
        """Clarification responses have empty transparency since no retrieval."""
        # Clarification question returned, no retrieval performed
        panel = build_transparency_panel([], [], [],
            "Could you please specify which policy you're asking about?", [])

        # All stages empty
        assert panel.retrieved_chunks == []
        assert panel.reranked_chunks == []
        assert panel.selected_chunks == []
        assert panel.cited_chunks == []