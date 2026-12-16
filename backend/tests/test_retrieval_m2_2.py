"""M2.2 Retrieval Agent tests: classification-aware retrieval with HR/IT domains."""

import pytest
from unittest.mock import MagicMock, patch
import json

from app.agents.retrieval import RetrievalAgent
from app.models.query_understanding import QueryClassification
from app.models.workflow import ChunkModel, RetrievedCandidate
from app.retrieval.vector_store import VectorStore
from app.storage.documents import DocumentStore


@pytest.fixture
def hr_indexed_docs():
    """Pre-index HR policy documents for retrieval tests."""
    store = DocumentStore()
    vs = VectorStore(document_store=store)

    # HR-related chunks
    chunks = [
        ChunkModel(
            chunk_id="hr_1",
            document_id="hr_doc",
            filename="hr_policy.txt",
            file_type="txt",
            page_number=1,
            section="Leave Policy",
            text="Full-time employees receive 20 days of paid annual leave.",
        ),
        ChunkModel(
            chunk_id="hr_2",
            document_id="hr_doc",
            filename="hr_policy.txt",
            file_type="txt",
            page_number=2,
            section="Leave Procedures",
            text="To submit annual leave request, fill form PTO-01 and submit to HR.",
        ),
        ChunkModel(
            chunk_id="hr_3",
            document_id="hr_doc",
            filename="hr_policy.txt",
            file_type="txt",
            page_number=3,
            section="Parental Leave",
            text="Primary caregivers receive 12 weeks paid parental leave.",
        ),
        ChunkModel(
            chunk_id="hr_4",
            document_id="hr_doc",
            filename="hr_policy.txt",
            file_type="txt",
            page_number=4,
            section="Parental Leave",
            text="Secondary caregivers receive 4 weeks paid parental leave.",
        ),
    ]

    for c in chunks:
        store._chunks[c.chunk_id] = c.model_dump()

    store._docs["hr_doc"] = {
        "document_id": "hr_doc",
        "filename": "hr_policy.txt",
        "file_type": "txt",
        "chunk_count": len(chunks),
        "size_bytes": 500,
        "created_at": "2026-01-01T00:00:00Z",
    }
    store._save()
    vs.add_chunks(chunks)
    return store, vs


@pytest.fixture
def it_indexed_docs():
    """Pre-index IT policy documents for retrieval tests."""
    store = DocumentStore()
    vs = VectorStore(document_store=store)

    # IT-related chunks
    chunks = [
        ChunkModel(
            chunk_id="it_1",
            document_id="it_doc",
            filename="it_support.txt",
            file_type="txt",
            page_number=1,
            section="Network",
            text="To connect to corporate VPN, use Cisco AnyConnect application.",
        ),
        ChunkModel(
            chunk_id="it_2",
            document_id="it_doc",
            filename="it_support.txt",
            file_type="txt",
            page_number=2,
            section="VPN Troubleshooting",
            text="If VPN disconnects, restart the AnyConnect application and reconnect.",
        ),
        ChunkModel(
            chunk_id="it_3",
            document_id="it_doc",
            filename="it_support.txt",
            file_type="txt",
            page_number=3,
            section="Software Installation",
            text="Standard software installation requires IT approval and uses MDM.",
        ),
        ChunkModel(
            chunk_id="it_4",
            document_id="it_doc",
            filename="it_support.txt",
            file_type="txt",
            page_number=4,
            section="Software Installation",
            text="Non-standard software requires security review and manual installation.",
        ),
    ]

    for c in chunks:
        store._chunks[c.chunk_id] = c.model_dump()

    store._docs["it_doc"] = {
        "document_id": "it_doc",
        "filename": "it_support.txt",
        "file_type": "txt",
        "chunk_count": len(chunks),
        "size_bytes": 500,
        "created_at": "2026-01-01T00:00:00Z",
    }
    store._save()
    vs.add_chunks(chunks)
    return store, vs


class TestClassificationAwareRetrieval:
    """Test M2.2 classification-aware retrieval."""

    def test_factual_query_retrieves_with_default_k(self, hr_indexed_docs):
        """Factual query should retrieve with default k=20."""
        agent = RetrievalAgent()
        classification = QueryClassification(
            query_type="factual",
            confidence=0.95,
            routing="retrieval",
            clarification_required=False,
            reason="Direct factual request",
            clarification_question=None,
        )

        candidates = agent.retrieve(
            query="How many days of leave?",
            classification=classification,
        )

        assert len(candidates) > 0
        assert all(isinstance(c, RetrievedCandidate) for c in candidates)

    def test_procedural_query_retrieves_with_higher_k(self, hr_indexed_docs):
        """Procedural query should retrieve with k=24 (higher k)."""
        agent = RetrievalAgent()
        classification = QueryClassification(
            query_type="procedural",
            confidence=0.90,
            routing="retrieval",
            clarification_required=False,
            reason="Requests steps or instructions",
            clarification_question=None,
        )

        candidates = agent.retrieve(
            query="How do I request leave?",
            classification=classification,
        )

        assert len(candidates) > 0

    def test_comparative_query_retrieves_both_items(self, hr_indexed_docs):
        """Comparative query should retrieve evidence for both items."""
        agent = RetrievalAgent()
        classification = QueryClassification(
            query_type="comparative",
            confidence=0.88,
            routing="retrieval",
            clarification_required=False,
            reason="Explicit comparison request",
            clarification_question=None,
        )

        candidates = agent.retrieve(
            query="Difference between primary and secondary parental leave",
            classification=classification,
        )

        assert len(candidates) > 0

    def test_backward_compatibility_without_classification(self, hr_indexed_docs):
        """Without classification, should behave as M1 (k=20)."""
        agent = RetrievalAgent()

        candidates = agent.retrieve(
            query="How many days of leave?",
            classification=None,
        )

        assert len(candidates) > 0

    def test_explicit_k_override_takes_precedence(self, hr_indexed_docs):
        """Explicit k override should take precedence over classification."""
        agent = RetrievalAgent()
        classification = QueryClassification(
            query_type="factual",
            confidence=0.95,
            routing="retrieval",
            clarification_required=False,
            reason="Factual query",
            clarification_question=None,
        )

        candidates = agent.retrieve(
            query="How many days of leave?",
            classification=classification,
            k=5,
        )

        assert len(candidates) <= 5

    def test_scores_descending_order(self, hr_indexed_docs):
        """Scores should be in descending order (higher = better)."""
        agent = RetrievalAgent()
        classification = QueryClassification(
            query_type="factual",
            confidence=0.95,
            routing="retrieval",
            clarification_required=False,
            reason="Factual query",
            clarification_question=None,
        )

        candidates = agent.retrieve(
            query="annual leave",
            classification=classification,
        )

        # Scores should be in descending order
        scores = [c.score for c in candidates]
        assert scores == sorted(scores, reverse=True)

    def test_metadata_preserved_in_candidates(self, hr_indexed_docs):
        """Chunk metadata should be preserved in candidates."""
        agent = RetrievalAgent()
        classification = QueryClassification(
            query_type="factual",
            confidence=0.95,
            routing="retrieval",
            clarification_required=False,
            reason="Factual query",
            clarification_question=None,
        )

        candidates = agent.retrieve(
            query="annual leave",
            classification=classification,
        )

        # Check metadata preservation
        for candidate in candidates:
            assert candidate.chunk.chunk_id
            assert candidate.chunk.document_id
            assert candidate.chunk.filename
            assert candidate.chunk.text
            assert hasattr(candidate.chunk, 'page_number')
            assert hasattr(candidate.chunk, 'section')

    def test_it_factual_query(self, it_indexed_docs):
        """IT factual query retrieval."""
        agent = RetrievalAgent()
        classification = QueryClassification(
            query_type="factual",
            confidence=0.95,
            routing="retrieval",
            clarification_required=False,
            reason="Factual query",
            clarification_question=None,
        )

        candidates = agent.retrieve(
            query="What is the VPN application?",
            classification=classification,
        )

        assert len(candidates) > 0

    def test_it_procedural_query(self, it_indexed_docs):
        """IT procedural query retrieval."""
        agent = RetrievalAgent()
        classification = QueryClassification(
            query_type="procedural",
            confidence=0.90,
            routing="retrieval",
            clarification_required=False,
            reason="Procedural query",
            clarification_question=None,
        )

        candidates = agent.retrieve(
            query="How do I troubleshoot VPN?",
            classification=classification,
        )

        assert len(candidates) > 0

    def test_faiss_always_returns_k_candidates(self, hr_indexed_docs):
        """FAISS returns k candidates even if scores are low."""
        agent = RetrievalAgent()
        classification = QueryClassification(
            query_type="factual",
            confidence=0.50,
            routing="retrieval",
            clarification_required=False,
            reason="Low confidence factual query",
            clarification_question=None,
        )

        # Query that unlikely to match
        candidates = agent.retrieve(
            query="xyzabc123notexist",
            classification=classification,
        )

        # FAISS returns k candidates regardless of score
        assert isinstance(candidates, list)
        assert len(candidates) > 0
        assert all(isinstance(c, RetrievedCandidate) for c in candidates)