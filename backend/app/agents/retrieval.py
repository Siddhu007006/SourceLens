"""Retrieval Agent: semantic search, reranking, and evidence-context selection.

M2.2: Classification-aware retrieval with type-dependent Top-K optimization.
"""
from typing import Optional

from app.core.config import settings
from app.models.query_understanding import QueryClassification
from app.models.workflow import ContextPackage, RetrievedCandidate, RerankedChunk
from app.retrieval.context_filter import ContextFilter
from app.retrieval.reranker import Reranker
from app.retrieval.retriever import Retriever


class RetrievalAgent:
    """Semantic search agent with classification-aware Top-K selection.

    M2.2 Enhancement:
    - Accepts optional QueryClassification to inform retrieval strategy
    - Type-aware K optimization: factual (20), procedural/comparative (24)
    - Backward compatible: classification=None behaves as M1 (k=20)
    - Preserves all existing functionality and score semantics
    """

    # Type-aware k configuration
    # Higher k for procedural/comparative to capture both items' evidence
    _TYPE_K_MAP = {
        "factual": settings.initial_retrieval_k,  # Default: 20
        "procedural": settings.initial_retrieval_k + 4,  # 24 for comprehensive steps
        "comparative": settings.initial_retrieval_k + 4,  # 24 for both sides' evidence
        "ambiguous": settings.initial_retrieval_k,  # Fallback (shouldn't reach retrieval)
    }

    def __init__(self, retriever: Retriever | None = None) -> None:
        self._retriever: Retriever | None = retriever
        self.reranker = Reranker()
        self.context_filter = ContextFilter()

    def _get_optimized_k(
        self,
        classification: Optional[QueryClassification] = None,
        k_override: Optional[int] = None,
    ) -> int:
        """Determine retrieval k based on query classification.

        Args:
            classification: QueryClassification from M2.1 (optional)
            k_override: Explicit k value (highest priority)

        Returns:
            int: Number of candidates to retrieve

        Logic:
        1. If k_override provided, use it (explicit parameter wins)
        2. If classification provided, use type-aware k
        3. Otherwise, use default (M1 behavior)
        """
        if k_override is not None:
            return k_override

        if classification is not None and classification.query_type in self._TYPE_K_MAP:
            return self._TYPE_K_MAP[classification.query_type]

        # Fallback to default configuration
        return settings.initial_retrieval_k

    def retrieve(
        self,
        query: str,
        document_ids: Optional[list[str]] = None,
        k: Optional[int] = None,
        classification: Optional[QueryClassification] = None,
    ) -> list[RetrievedCandidate]:
        """Retrieve candidate chunks with optional classification-aware k.

        Args:
            query: User query or rewritten query
            document_ids: Optional document scope
            k: Optional explicit k override
            classification: QueryClassification from M2.1 (M2.2 extension)

        Returns:
            List of RetrievedCandidate with original FAISS scores preserved
        """
        # Load the on-disk FAISS metadata on demand so new uploads/deletions are visible.
        if self._retriever is None:
            self._retriever = Retriever()

        # Determine final k value
        final_k = self._get_optimized_k(classification, k)

        return self._retriever.retrieve(query=query, document_ids=document_ids, k=final_k)

    def rerank(self, query: str, candidates: list[RetrievedCandidate]) -> list[RerankedChunk]:
        """Rerank candidates preserving original FAISS scores.

        No additional LLM/embedding calls; score-preserving sort only.
        """
        return self.reranker.rerank(query=query, candidates=candidates)

    def build_context(
        self,
        question: str,
        rewritten_query: str,
        reranked: list[RerankedChunk],
        document_ids: Optional[list[str]] = None,
    ) -> ContextPackage:
        """Build final context package with metadata preservation."""
        return self.context_filter.filter(
            question=question,
            rewritten_query=rewritten_query,
            reranked=reranked,
            document_ids=document_ids,
        )