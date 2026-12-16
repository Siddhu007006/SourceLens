'''Test for BI-01 citation attribution fix.'''
import pytest
from app.generation.citation_validator import extract_citations
from app.models.workflow import ContextPackage, RerankedChunk, ChunkModel

def test_repeated_citation_marker_single_evidence():
    '''When answer contains repeated [S3] markers, only 1 citation card should be returned.'''
    # Create 5 selected chunks
    chunks = []
    for i in range(1, 6):
        chunk = ChunkModel(
            chunk_id=f'chunk_{i}',
            document_id='doc1',
            filename=f'document{i}.pdf',
            file_type='pdf',
            page_number=i,
            section='Section A',
            text=f'This is evidence from chunk {i}.'
        )
        chunks.append(RerankedChunk(chunk=chunk, score=1.0, rerank_score=1.0))

    context = ContextPackage(
        question='Test question',
        rewritten_query='Test question',
        selected_chunks=chunks,
        source_metadata=[]
    )

    # Answer that cites ONLY [S3], but multiple times
    answer = 'According to the evidence [S3], we can see that [S3] confirms the finding. This is stated in [S3].'

    citations = extract_citations(
        answer=answer,
        context=context,
        grounding_result=None,
        confidence='HIGH'
    )

    # Should return exactly 1 citation (chunk_3), not 5 and not 3
    assert len(citations) == 1, f'Expected 1 citation, got {len(citations)}'
    assert citations[0].chunk_id == 'chunk_3', f'Expected chunk_3, got {citations[0].chunk_id}'
    assert citations[0].filename == 'document3.pdf'


def test_non_consecutive_markers():
    '''When answer contains [S2] and [S5], return exactly 2 citations in marker order.'''
    chunks = []
    for i in range(1, 6):
        chunk = ChunkModel(
            chunk_id=f'chunk_{i}',
            document_id='doc1',
            filename=f'document{i}.pdf',
            file_type='pdf',
            page_number=i,
            section='Section A',
            text=f'Evidence {i}'
        )
        chunks.append(RerankedChunk(chunk=chunk, score=1.0, rerank_score=1.0))

    context = ContextPackage(
        question='Test',
        rewritten_query='Test',
        selected_chunks=chunks,
        source_metadata=[]
    )

    answer = 'First point [S2]. Second point [S5].'

    citations = extract_citations(answer, context, None, 'HIGH')

    assert len(citations) == 2
    assert citations[0].chunk_id == 'chunk_2'
    assert citations[1].chunk_id == 'chunk_5'


def test_no_uncited_chunks_returned():
    '''Verify uncited chunks are not returned as citations.'''
    chunks = []
    for i in range(1, 6):
        chunk = ChunkModel(
            chunk_id=f'chunk_{i}',
            document_id='doc1',
            filename=f'document{i}.pdf',
            file_type='pdf',
            page_number=i,
            section='Section A',
            text=f'Evidence {i}'
        )
        chunks.append(RerankedChunk(chunk=chunk, score=1.0, rerank_score=1.0))

    context = ContextPackage(
        question='Test',
        rewritten_query='Test',
        selected_chunks=chunks,
        source_metadata=[]
    )

    # Answer cites only S1 and S3, NOT S2, S4, or S5
    answer = 'Based on [S1] and [S3], we conclude...'

    citations = extract_citations(answer, context, None, 'HIGH')

    assert len(citations) == 2
    cited_ids = {c.chunk_id for c in citations}
    assert cited_ids == {'chunk_1', 'chunk_3'}
    # Verify uncited chunks are NOT present
    assert 'chunk_2' not in cited_ids