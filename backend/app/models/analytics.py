"""Pydantic models for analytics API responses."""
from typing import List, Optional, Dict, Any
from pydantic import BaseModel, Field


class QueryEventSummary(BaseModel):
    """Summary of a single query execution event."""
    event_id: str
    conversation_id: Optional[str] = None
    turn_index: Optional[int] = None
    original_query: str
    refined_query: Optional[str] = None
    timestamp: str
    knowledge_domain: Optional[str] = None
    query_type: Optional[str] = None
    classification_confidence: Optional[float] = None
    resolution_path: Optional[str] = None
    clarification_required: bool = False
    clarification_outcome: Optional[str] = None
    retrieved_count: int = 0
    reranked_count: int = 0
    selected_count: int = 0
    cited_count: int = 0
    confidence_level: Optional[str] = None
    numeric_confidence_score: Optional[float] = None
    grounding_status: Optional[str] = None
    resolution_status: str
    processing_duration_ms: Optional[float] = None
    retrieval_retry_count: int = 0
    query_rewrite_applied: bool = False


class AnalyticsOverview(BaseModel):
    """High-level analytics overview."""
    total_queries: int
    resolved_queries: int
    unanswered_queries: int
    low_confidence_responses: int
    clarification_frequency: int
    mean_numeric_confidence: Optional[float] = None
    identified_knowledge_gaps: int
    query_activity_trend: List[Dict[str, Any]] = Field(default_factory=list)
    confidence_trend: List[Dict[str, Any]] = Field(default_factory=list)


class QueryAnalytics(BaseModel):
    """Detailed query analytics."""
    classification_distribution: Dict[str, int]
    resolution_outcome_distribution: Dict[str, int]
    common_resolution_paths: List[Dict[str, Any]]
    frequent_queries: List[Dict[str, Any]]
    recurring_themes: List[Dict[str, Any]]
    clarification_statistics: Dict[str, Any]
    recent_queries: List[QueryEventSummary]


class KnowledgeGap(BaseModel):
    """A detected potential knowledge gap."""
    gap_id: str
    topic: str
    knowledge_domain: Optional[str] = None
    query_frequency: int
    insufficient_evidence_count: int
    low_confidence_count: int
    retrieval_relevance_avg: Optional[float] = None
    supporting_documents: int
    first_occurrence: str
    latest_occurrence: str
    detection_timestamp: str
    explanation: str
    query_references: List[Dict[str, Any]] = Field(default_factory=list)


class KnowledgeGapSummary(BaseModel):
    """Summary of knowledge gap detection results."""
    total_gaps: int
    gaps_by_domain: Dict[str, int]
    gaps: List[KnowledgeGap]


class RetrievalQualityMetrics(BaseModel):
    """Retrieval quality metrics."""
    retrieval_success_rate: float
    insufficient_evidence_rate: float
    retrieved_chunks_total: int
    reranked_chunks_total: int
    selected_chunks_total: int
    cited_chunks_total: int
    mean_cosine_similarity: Optional[float] = None
    answer_confidence_trend: List[Dict[str, Any]] = Field(default_factory=list)
    grounding_distribution: Dict[str, int]
    mean_query_latency_ms: Optional[float] = None


class DomainAnalytics(BaseModel):
    """Domain-specific analytics."""
    domain: str
    document_count: int
    query_volume: int
    resolution_outcomes: Dict[str, int]
    mean_confidence: Optional[float] = None
    knowledge_gaps: int


class AnalyticsFilters(BaseModel):
    """Filters for analytics queries."""
    domain: Optional[str] = None
    query_type: Optional[str] = None
    start_date: Optional[str] = None
    end_date: Optional[str] = None
    confidence_level: Optional[str] = None
    resolution_status: Optional[str] = None


class PaginatedResponse(BaseModel):
    """Paginated response wrapper."""
    items: List[Any]
    total: int
    limit: int
    offset: int
    has_more: bool