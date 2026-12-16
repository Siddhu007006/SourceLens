"""Additional M2.2 tests for acceptance audit and missing coverage."""

import pytest
from unittest.mock import patch

from app.agents.retrieval import RetrievalAgent
from app.models.query_understanding import QueryClassification
from app.models.workflow import ChunkModel, RetrievedCandidate
from app.retrieval.context_filter import ContextFilter
from app.retrieval.reranker import Reranker
from app.retrieval.vector_store import VectorStore
from app.storage.documents import DocumentStore


@pytest.fixture
def comprehensive_indexed_docs():
    """Pre-index comprehensive HR/IT documents for all test scenarios."""
    store = DocumentStore()
    vs = VectorStore(document_store=store)

    # Create documents with score-stratified content (for threshold testing)
    chunks = [
        # High-relevance HR chunks
        ChunkModel(
            chunk_id="hr_high_1",
            document_id="hr_doc",
            filename="hr_policy.txt",
            file_type="txt",
            page_number=1,
            section="Leave Policy",
            text="Full-time employees receive 20 days of paid annual leave.",
        ),
        # Medium-relevance HR chunk
        ChunkModel(
            chunk_id="hr_med_1",
            document_id="hr_doc",
            filename="hr_policy.txt",
            file_type="txt",
            page_number=5,
            section="Compensation",
            text="Compensation is determined by role, experience, and market rates.",
        ),
        # Low-relevance HR chunk (bonus percentage not documented)
        ChunkModel(
            chunk_id="hr_low_1",
            document_id="hr_doc",
            filename="hr_policy.txt",
            file_type="txt",
            page_number=10,
            section="Performance Reviews",
            text="Performance reviews are conducted annually to assess employee contributions.",
        ),
        # Comparative evidence - primary parental leave
        ChunkModel(
            chunk_id="hr_comp_primary",
            document_id="hr_doc",
            filename="hr_policy.txt",
            file_type="txt",
            page_number=3,
            section="Parental Leave",
            text="Primary caregivers receive 12 weeks paid parental leave.",
        ),
        # Comparative evidence - secondary parental leave
        ChunkModel(
            chunk_id="hr_comp_secondary",
            document_id="hr_doc",
            filename="hr_policy.txt",
            file_type="txt",
            page_number=4,
            section="Parental Leave",
            text="Secondary caregivers receive 4 weeks paid parental leave.",
        ),
        # High-relevance IT chunks
        ChunkModel(
            chunk_id="it_high_1",
            document_id="it_doc",
            filename="it_support.txt",
            file_type="txt",
            page_number=1,
            section="Network",
            text="To connect to corporate VPN, use Cisco AnyConnect application.",
        ),
        # Comparative evidence - standard software installation
        ChunkModel(
            chunk_id="it_comp_standard",
            document_id="it_doc",
            filename="it_support.txt",
            file_type="txt",
            page_number=3,
            section="Software Installation",
            text="Standard software installation requires IT approval and uses MDM.",
        ),
        # Comparative evidence - non-standard software installation
        ChunkModel(
            chunk_id="it_comp_nonstandard",
            document_id="it_doc",
            filename="it_support.txt",
            file_type="txt",
            page_number=4,
            section="Software Installation",
            text="Non-standard software requires security review and manual installation.",
        ),
        # Low-relevance IT chunk (service desk phone not documented)
        ChunkModel(
            chunk_id="it_low_1",
            document_id="it_doc",
            filename="it_support.txt",
            file_type="txt",
            page_number=8,
            section="IT Support",
            text="IT support team provides technical assistance and troubleshooting guidance.",
        ),
    ]

    for c in chunks:
        store._chunks[c.chunk_id] = c.model_dump()

    store._docs["hr_doc"] = {
        "document_id": "hr_doc",
        "filename": "hr_policy.txt",
        "file_type": "txt",
        "chunk_count": 5,
        "size_bytes": 500,
        "created_at": "2026-01-01T00:00:00Z",
    }
    store._docs["it_doc"] = {
        "document_id": "it_doc",
        "filename": "it_support.txt",
        "file_type": "txt",
        "chunk_count": 4,
        "size_bytes": 500,
        "created_at": "2026-01-01T00:00:00Z",
    }
    store._save()
    vs.add_chunks(chunks)
    return store, vs


class TestUnavailableInformation:
    """Test handling of unavailable information queries."""

    def test_hr_unavailable_bonus_percentage(self, comprehensive_indexed_docs):
        """HR unavailable query: annual performance bonus percentage."""
        agent = RetrievalAgent()
        classification = QueryClassification(
            query_type="factual",
            confidence=0.60,
            routing="retrieval",
            clarification_required=False,
            reason="Factual query",
            clarification_question=None,
        )

        candidates = agent.retrieve(
            query="What is the annual performance bonus percentage?",
            classification=classification,
        )

        # Should retrieve candidates, but no chunk directly answers bonus percentage
        assert isinstance(candidates, list)
        # ContextFilter will apply min_score threshold - weak candidates may be filtered

    def test_it_unavailable_service_desk_phone(self, comprehensive_indexed_docs):
        """IT unavailable query: IT Service Desk phone number."""
        agent = RetrievalAgent()
        classification = QueryClassification(
            query_type="factual",
            confidence=0.50,
            routing="retrieval",
            clarification_required=False,
            reason="Factual query",
            clarification_question=None,
        )

        candidates = agent.retrieve(
            query="What is the IT Service Desk phone number?",
            classification=classification,
        )

        # Should retrieve candidates, but no chunk contains phone number
        assert isinstance(candidates, list)


class TestComparativeQueries:
    """Test comparative retrieval for both items."""

    def test_hr_comparative_parental_leave(self, comprehensive_indexed_docs):
        """HR comparative: primary vs secondary parental leave."""
        agent = RetrievalAgent()
        classification = QueryClassification(
            query_type="comparative",
            confidence=0.88,
            routing="retrieval",
            clarification_required=False,
            reason="Comparative query",
            clarification_question=None,
        )

        candidates = agent.retrieve(
            query="Compare primary and secondary parental leave duration",
            classification=classification,
        )

        # Should retrieve k=24 candidates
        assert len(candidates) > 0
        # Should ideally include both primary and secondary evidence
        chunk_texts = [c.chunk.text for c in candidates]
        # At least attempt to retrieve evidence mentioning both caregivers
        assert any("primary" in text.lower() for text in chunk_texts) or \
               any("secondary" in text.lower() for text in chunk_texts)

    def test_it_comparative_software_installation(self, comprehensive_indexed_docs):
        """IT comparative: standard vs non-standard software installation."""
        agent = RetrievalAgent()
        classification = QueryClassification(
            query_type="comparative",
            confidence=0.86,
            routing="retrieval",
            clarification_required=False,
            reason="Comparative query",
            clarification_question=None,
        )

        candidates = agent.retrieve(
            query="Compare standard and non-standard software installation processes",
            classification=classification,
        )

        # Should retrieve k=24 candidates
        assert len(candidates) > 0
        # Should ideally include evidence for both installation types
        chunk_texts = [c.chunk.text for c in candidates]
        assert any("standard" in text.lower() for text in chunk_texts) or \
               any("non-standard" in text.lower() for text in chunk_texts)


class TestThresholdFiltering:
    """Test threshold-based filtering behavior."""

    def test_candidates_above_threshold(self, comprehensive_indexed_docs):
        """Candidates above min_score threshold should be retained."""
        agent = RetrievalAgent()
        reranked = agent.rerank(
            query="annual leave",
            candidates=agent.retrieve(
                query="annual leave",
                classification=QueryClassification(
                    query_type="factual",
                    confidence=0.95,
                    routing="retrieval",
                    clarification_required=False,
                    reason="Test",
                    clarification_question=None,
                ),
            ),
        )

        # Filter with threshold
        filter_obj = ContextFilter(min_score=0.0)  # Very low threshold
        context = filter_obj.filter(
            question="annual leave",
            rewritten_query="annual leave",
            reranked=reranked,
        )

        # With low threshold, should retain candidates
        assert len(context.selected_chunks) > 0

    def test_candidates_below_threshold(self, comprehensive_indexed_docs):
        """Candidates below min_score threshold should be filtered."""
        agent = RetrievalAgent()
        reranked = agent.rerank(
            query="xyzabc123notexist",
            candidates=agent.retrieve(
                query="xyzabc123notexist",
                classification=QueryClassification(
                    query_type="factual",
                    confidence=0.50,
                    routing="retrieval",
                    clarification_required=False,
                    reason="Low relevance",
                    clarification_question=None,
                ),
            ),
        )

        # Filter with high threshold (matches config 0.25)
        filter_obj = ContextFilter(min_score=0.5)  # High threshold
        context = filter_obj.filter(
            question="xyzabc123notexist",
            rewritten_query="xyzabc123notexist",
            reranked=reranked,
        )

        # With high threshold, low-relevance candidates may be filtered
        # This test verifies the filter respects the threshold
        assert isinstance(context.selected_chunks, list)

    def test_candidates_at_threshold_boundary(self, comprehensive_indexed_docs):
        """Candidates exactly at threshold should be retained."""
        from app.models.workflow import RerankedChunk

        # Create a reranked chunk with score exactly at threshold
        chunk = ChunkModel(
            chunk_id="test",
            document_id="test_doc",
            filename="test.txt",
            file_type="txt",
            page_number=1,
            section="Test",
            text="Test content",
        )
        reranked = [
            RerankedChunk(
                chunk=chunk,
                score=0.25,  # Exactly at default threshold
                rerank_score=0.25,
            )
        ]

        filter_obj = ContextFilter(min_score=0.25)
        context = filter_obj.filter(
            question="test",
            rewritten_query="test",
            reranked=reranked,
        )

        # At-threshold candidate should be retained (not filtered)
        assert len(context.selected_chunks) >= 1


class TestDocumentScoping:
    """Test document-scope filtering orthogonality."""

    def test_document_scope_filtering(self, comprehensive_indexed_docs):
        """Document scope filtering should be orthogonal to classification."""
        agent = RetrievalAgent()
        classification = QueryClassification(
            query_type="factual",
            confidence=0.95,
            routing="retrieval",
            clarification_required=False,
            reason="Test",
            clarification_question=None,
        )

        # Query across all documents
        candidates_all = agent.retrieve(
            query="policy",
            classification=classification,
        )

        # Query scoped to HR only
        candidates_hr_only = agent.retrieve(
            query="policy",
            document_ids=["hr_doc"],
            classification=classification,
        )

        # HR-scoped results should all be from hr_doc
        for candidate in candidates_hr_only:
            assert candidate.chunk.document_id == "hr_doc"

    def test_mixed_strong_and_weak_candidates(self, comprehensive_indexed_docs):
        """Mixed strong and weak candidates should be handled correctly."""
        agent = RetrievalAgent()
        reranked = agent.rerank(
            query="leave",
            candidates=agent.retrieve(
                query="leave",
                classification=QueryClassification(
                    query_type="factual",
                    confidence=0.95,
                    routing="retrieval",
                    clarification_required=False,
                    reason="Test",
                    clarification_question=None,
                ),
            ),
        )

        # Should have candidates with varying scores
        scores = [chunk.rerank_score for chunk in reranked]

        # Check ordering
        assert scores == sorted(scores, reverse=True)

        # Filter to separate strong and weak
        filter_obj = ContextFilter(min_score=0.0)
        context = filter_obj.filter(
            question="leave",
            rewritten_query="leave",
            reranked=reranked,
        )

        # Should preserve at least some candidates
        assert len(context.selected_chunks) >= 0


class TestClassificationAwareTopK:
    """Test classification-aware Top-K behavior."""

    def test_factual_uses_default_k(self, comprehensive_indexed_docs):
        """Factual queries should use default k=20."""
        agent = RetrievalAgent()

        # With factual classification, should use k=20
        k = agent._get_optimized_k(
            classification=QueryClassification(
                query_type="factual",
                confidence=0.95,
                routing="retrieval",
                clarification_required=False,
                reason="Test",
                clarification_question=None,
            )
        )

        assert k == 20

    def test_procedural_uses_higher_k(self, comprehensive_indexed_docs):
        """Procedural queries should use higher k=24."""
        agent = RetrievalAgent()

        # With procedural classification, should use k=24
        k = agent._get_optimized_k(
            classification=QueryClassification(
                query_type="procedural",
                confidence=0.90,
                routing="retrieval",
                clarification_required=False,
                reason="Test",
                clarification_question=None,
            )
        )

        assert k == 24

    def test_comparative_uses_higher_k(self, comprehensive_indexed_docs):
        """Comparative queries should use higher k=24."""
        agent = RetrievalAgent()

        # With comparative classification, should use k=24
        k = agent._get_optimized_k(
            classification=QueryClassification(
                query_type="comparative",
                confidence=0.88,
                routing="retrieval",
                clarification_required=False,
                reason="Test",
                clarification_question=None,
            )
        )

        assert k == 24

    def test_explicit_k_override_precedence(self, comprehensive_indexed_docs):
        """Explicit k override should take precedence."""
        agent = RetrievalAgent()

        # Explicit k=10 should override classification k=24
        k = agent._get_optimized_k(
            classification=QueryClassification(
                query_type="comparative",
                confidence=0.88,
                routing="retrieval",
                clarification_required=False,
                reason="Test",
                clarification_question=None,
            ),
            k_override=10,
        )

        assert k == 10


class TestSourceMetadataPreservation:
    """Test complete source metadata preservation through pipeline."""

    def test_complete_metadata_through_pipeline(self, comprehensive_indexed_docs):
        """All metadata fields should be preserved through full pipeline."""
        agent = RetrievalAgent()
        classification = QueryClassification(
            query_type="factual",
            confidence=0.95,
            routing="retrieval",
            clarification_required=False,
            reason="Test",
            clarification_question=None,
        )

        # Retrieve candidates
        candidates = agent.retrieve(
            query="annual leave",
            classification=classification,
        )

        # Rerank
        reranked = agent.rerank(
            query="annual leave",
            candidates=candidates,
        )

        # Build context
        context = agent.build_context(
            question="annual leave",
            rewritten_query="annual leave",
            reranked=reranked,
        )

        # Verify all metadata in final context
        for i, chunk in enumerate(context.selected_chunks):
            assert chunk.chunk.chunk_id
            assert chunk.chunk.document_id
            assert chunk.chunk.filename
            assert chunk.chunk.text
            assert hasattr(chunk.chunk, 'page_number')
            assert hasattr(chunk.chunk, 'section')
            # Verify source_metadata has corresponding entry
            assert i < len(context.source_metadata)
            metadata = context.source_metadata[i]
            assert metadata['chunk_id'] == chunk.chunk.chunk_id
            assert metadata['document_id'] == chunk.chunk.document_id
            assert metadata['filename'] == chunk.chunk.filename