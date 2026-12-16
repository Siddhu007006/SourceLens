"""Test grouped citation extraction [S1, S3] patterns."""
import pytest
from app.generation.citation_validator import extract_citations
from app.models.workflow import ContextPackage, RerankedChunk, ChunkModel


def test_grouped_citation_extraction():
    """Test that grouped citations like [S1, S3] are properly extracted."""
    chunks = [
        RerankedChunk(
            chunk=ChunkModel(
                chunk_id="chunk-1",
                document_id="doc-1",
                filename="file1.pdf",
                file_type="pdf",
                text="Content 1",
                page_number=1,
                section=None
            ),
            score=0.9,
            rerank_score=0.9
        ),
        RerankedChunk(
            chunk=ChunkModel(
                chunk_id="chunk-2",
                document_id="doc-1",
                filename="file1.pdf",
                file_type="pdf",
                text="Content 2",
                page_number=2,
                section=None
            ),
            score=0.8,
            rerank_score=0.8
        ),
        RerankedChunk(
            chunk=ChunkModel(
                chunk_id="chunk-3",
                document_id="doc-2",
                filename="file2.pdf",
                file_type="pdf",
                text="Content 3",
                page_number=1,
                section=None
            ),
            score=0.7,
            rerank_score=0.7
        )
    ]

    context = ContextPackage(
        question="Test question",
        rewritten_query="Test question",
        selected_chunks=chunks
    )

    answer_with_grouped = "Here is info from [S1, S3] and also [S2]."
    citations = extract_citations(answer_with_grouped, context, None)

    assert len(citations) == 3
    assert citations[0].chunk_id == "chunk-1"
    assert citations[1].chunk_id == "chunk-3"
    assert citations[2].chunk_id == "chunk-2"

    answer_no_spaces = "Data from [S1,S3] is relevant."
    citations2 = extract_citations(answer_no_spaces, context, None)

    assert len(citations2) == 2
    assert citations2[0].chunk_id == "chunk-1"
    assert citations2[1].chunk_id == "chunk-3"


def test_mixed_citation_patterns():
    """Test mix of individual and grouped citations."""
    chunks = [
        RerankedChunk(
            chunk=ChunkModel(
                chunk_id=f"chunk-{i}",
                document_id="doc-1",
                filename="file.pdf",
                file_type="pdf",
                text=f"Content {i}",
                page_number=i,
                section=None
            ),
            score=1.0 - i*0.1,
            rerank_score=1.0 - i*0.1
        ) for i in range(1, 5)
    ]

    context = ContextPackage(
        question="Test",
        rewritten_query="Test",
        selected_chunks=chunks
    )

    answer = "Single [S1] and grouped [S2, S4] and another [S3]."
    citations = extract_citations(answer, context, None)

    assert len(citations) == 4
    assert [c.chunk_id for c in citations] == ["chunk-1", "chunk-2", "chunk-4", "chunk-3"]