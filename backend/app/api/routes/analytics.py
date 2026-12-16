"""Analytics API endpoints for M4.1.

Provides endpoints for query analytics, knowledge gap detection, and domain statistics.
"""
from typing import Optional, List
from datetime import datetime, timedelta

from fastapi import APIRouter, HTTPException, Query

from app.models.analytics import (
    AnalyticsOverview,
    QueryAnalytics,
    KnowledgeGapSummary,
    RetrievalQualityMetrics,
    DomainAnalytics,
    AnalyticsFilters,
    QueryEventSummary,
)
from app.storage.analytics import AnalyticsStore
from app.analytics.theme_analysis import ThemeAnalyzer
from app.analytics.knowledge_gap import KnowledgeGapDetector

router = APIRouter()


@router.get("/analytics/overview", response_model=AnalyticsOverview)
def get_analytics_overview(
    domain: Optional[str] = Query(None),
    start_date: Optional[str] = Query(None),
    end_date: Optional[str] = Query(None),
) -> AnalyticsOverview:
    """Get high-level analytics overview."""
    analytics = AnalyticsStore()

    # Get all events with filters
    events = analytics.get_query_events(
        limit=10000,
        domain=domain,
        start_date=start_date,
        end_date=end_date,
    )

    total_queries = len(events)

    # Count by resolution status
    resolution_counts = {}
    for event in events:
        status = event["resolution_status"]
        resolution_counts[status] = resolution_counts.get(status, 0) + 1

    resolved_queries = resolution_counts.get("successfully_resolved", 0)
    unanswered_queries = resolution_counts.get("unanswered", 0)
    low_confidence_responses = resolution_counts.get("low_confidence", 0)
    clarification_frequency = resolution_counts.get("clarification_required", 0)

    # Calculate mean numeric confidence
    confidence_scores = [
        e["numeric_confidence_score"]
        for e in events
        if e["numeric_confidence_score"] is not None
    ]
    mean_confidence = (
        sum(confidence_scores) / len(confidence_scores)
        if confidence_scores
        else None
    )

    # Get knowledge gaps
    gap_detector = KnowledgeGapDetector(analytics)
    gaps = gap_detector.detect_knowledge_gaps(domain=domain, refresh=False)
    identified_knowledge_gaps = len(gaps)

    # Activity trend (last 7 days)
    query_activity_trend = _build_activity_trend(events, days=7)

    # Confidence trend
    confidence_trend = _build_confidence_trend(events, days=7)

    return AnalyticsOverview(
        total_queries=total_queries,
        resolved_queries=resolved_queries,
        unanswered_queries=unanswered_queries,
        low_confidence_responses=low_confidence_responses,
        clarification_frequency=clarification_frequency,
        mean_numeric_confidence=mean_confidence,
        identified_knowledge_gaps=identified_knowledge_gaps,
        query_activity_trend=query_activity_trend,
        confidence_trend=confidence_trend,
    )


@router.get("/analytics/queries", response_model=QueryAnalytics)
def get_query_analytics(
    domain: Optional[str] = Query(None),
    start_date: Optional[str] = Query(None),
    end_date: Optional[str] = Query(None),
    limit: int = Query(50, ge=1, le=200),
) -> QueryAnalytics:
    """Get detailed query analytics."""
    analytics = AnalyticsStore()
    theme_analyzer = ThemeAnalyzer(analytics)

    events = analytics.get_query_events(
        limit=limit,
        domain=domain,
        start_date=start_date,
        end_date=end_date,
    )

    # Classification distribution
    classification_counts = {}
    for event in events:
        qtype = event["query_type"] or "unclassified"
        classification_counts[qtype] = classification_counts.get(qtype, 0) + 1

    # Resolution outcome distribution
    resolution_distribution = analytics.get_resolution_statistics(
        domain=domain,
        start_date=start_date,
        end_date=end_date,
    )

    # Common resolution paths
    path_counts = {}
    for event in events:
        path = event.get("resolution_path") or "unknown"
        path_counts[path] = path_counts.get(path, 0) + 1
    common_resolution_paths = [
        {"path": path, "count": count}
        for path, count in sorted(path_counts.items(), key=lambda x: x[1], reverse=True)[:10]
    ]

    # Frequent queries
    frequent_queries = theme_analyzer.get_frequent_queries(
        limit=10,
        domain=domain,
    )

    # Recurring themes
    recurring_themes = theme_analyzer.get_query_themes(limit=10, domain=domain)

    # Clarification statistics
    clarification_events = analytics.get_query_events(
        limit=1000,
        domain=domain,
        resolution_status="clarification_required",
    )
    clarification_stats = {
        "total": len(clarification_events),
        "by_domain": {},
    }
    for event in clarification_events:
        d = event["knowledge_domain"] or "unclassified"
        clarification_stats["by_domain"][d] = clarification_stats["by_domain"].get(d, 0) + 1

    # Recent queries
    recent_queries = [
        QueryEventSummary(**{
            "event_id": e["event_id"],
            "conversation_id": e["conversation_id"],
            "turn_index": e["turn_index"],
            "original_query": e["original_query"],
            "refined_query": e["refined_query"],
            "timestamp": e["timestamp"],
            "knowledge_domain": e["knowledge_domain"],
            "query_type": e["query_type"],
            "classification_confidence": e["classification_confidence"],
            "resolution_path": e.get("resolution_path"),
            "clarification_required": e["clarification_required"],
            "clarification_outcome": e["clarification_outcome"],
            "retrieved_count": e["retrieved_count"],
            "reranked_count": e["reranked_count"],
            "selected_count": e["selected_count"],
            "cited_count": e["cited_count"],
            "confidence_level": e["confidence_level"],
            "numeric_confidence_score": e["numeric_confidence_score"],
            "grounding_status": e["grounding_status"],
            "resolution_status": e["resolution_status"],
            "processing_duration_ms": e["processing_duration_ms"],
            "retrieval_retry_count": e["retrieval_retry_count"],
            "query_rewrite_applied": e["query_rewrite_applied"],
        })
        for e in events[:20]
    ]

    return QueryAnalytics(
        classification_distribution=classification_counts,
        resolution_outcome_distribution=resolution_distribution,
        common_resolution_paths=common_resolution_paths,
        frequent_queries=frequent_queries,
        recurring_themes=recurring_themes,
        clarification_statistics=clarification_stats,
        recent_queries=recent_queries,
    )


@router.get("/analytics/knowledge-gaps", response_model=KnowledgeGapSummary)
def get_knowledge_gaps(
    domain: Optional[str] = Query(None),
    refresh: bool = Query(False),
) -> KnowledgeGapSummary:
    """Get detected potential knowledge gaps."""
    analytics = AnalyticsStore()
    gap_detector = KnowledgeGapDetector(analytics)

    gaps = gap_detector.detect_knowledge_gaps(domain=domain, refresh=refresh)

    # Count by domain
    gaps_by_domain = {}
    for gap in gaps:
        d = gap["knowledge_domain"] or "unclassified"
        gaps_by_domain[d] = gaps_by_domain.get(d, 0) + 1

    return KnowledgeGapSummary(
        total_gaps=len(gaps),
        gaps_by_domain=gaps_by_domain,
        gaps=gaps,
    )


@router.get("/analytics/retrieval-quality", response_model=RetrievalQualityMetrics)
def get_retrieval_quality(
    domain: Optional[str] = Query(None),
    start_date: Optional[str] = Query(None),
    end_date: Optional[str] = Query(None),
) -> RetrievalQualityMetrics:
    """Get retrieval quality metrics."""
    analytics = AnalyticsStore()

    events = analytics.get_query_events(
        limit=10000,
        domain=domain,
        start_date=start_date,
        end_date=end_date,
    )

    if not events:
        return RetrievalQualityMetrics(
            retrieval_success_rate=0.0,
            insufficient_evidence_rate=0.0,
            retrieved_chunks_total=0,
            reranked_chunks_total=0,
            selected_chunks_total=0,
            cited_chunks_total=0,
            grounding_distribution={},
        )

    total = len(events)

    # Calculate rates
    insufficient_count = sum(
        1 for e in events
        if e["resolution_status"] == "insufficient_evidence"
    )
    retrieval_success_rate = (total - insufficient_count) / total if total > 0 else 0
    insufficient_evidence_rate = insufficient_count / total if total > 0 else 0

    # Stage counts
    retrieved_chunks_total = sum(e["retrieved_count"] for e in events)
    reranked_chunks_total = sum(e["reranked_count"] for e in events)
    selected_chunks_total = sum(e["selected_count"] for e in events)
    cited_chunks_total = sum(e["cited_count"] for e in events)

    # Mean cosine similarity
    all_scores = []
    for e in events:
        if e.get("retrieval_scores"):
            all_scores.extend(e["retrieval_scores"])
    mean_cosine = (
        sum(all_scores) / len(all_scores)
        if all_scores
        else None
    )

    # Grounding distribution
    grounding_distribution = {}
    for e in events:
        gs = e["grounding_status"] or "unknown"
        grounding_distribution[gs] = grounding_distribution.get(gs, 0) + 1

    # Mean query latency
    latencies = [
        e["processing_duration_ms"]
        for e in events
        if e["processing_duration_ms"] is not None
    ]
    mean_latency = (
        sum(latencies) / len(latencies)
        if latencies
        else None
    )

    # Confidence trend
    confidence_trend = _build_confidence_trend(events, days=7)

    return RetrievalQualityMetrics(
        retrieval_success_rate=retrieval_success_rate,
        insufficient_evidence_rate=insufficient_evidence_rate,
        retrieved_chunks_total=retrieved_chunks_total,
        reranked_chunks_total=reranked_chunks_total,
        selected_chunks_total=selected_chunks_total,
        cited_chunks_total=cited_chunks_total,
        mean_cosine_similarity=mean_cosine,
        answer_confidence_trend=confidence_trend,
        grounding_distribution=grounding_distribution,
        mean_query_latency_ms=mean_latency,
    )


@router.get("/analytics/domains", response_model=List[DomainAnalytics])
def get_domain_analytics(
    start_date: Optional[str] = Query(None),
    end_date: Optional[str] = Query(None),
) -> List[DomainAnalytics]:
    """Get domain-specific analytics."""
    analytics = AnalyticsStore()
    gap_detector = KnowledgeGapDetector(analytics)

    # Get all events grouped by domain
    all_events = analytics.get_query_events(limit=10000, start_date=start_date, end_date=end_date)

    # Group by domain
    domain_data = {}
    for event in all_events:
        domain = event["knowledge_domain"] or "unclassified"
        if domain not in domain_data:
            domain_data[domain] = {
                "query_volume": 0,
                "resolution_outcomes": {},
                "confidence_scores": [],
            }
        domain_data[domain]["query_volume"] += 1

        status = event["resolution_status"]
        domain_data[domain]["resolution_outcomes"][status] = (
            domain_data[domain]["resolution_outcomes"].get(status, 0) + 1
        )

        if event["numeric_confidence_score"] is not None:
            domain_data[domain]["confidence_scores"].append(
                event["numeric_confidence_score"]
            )

    # Get document counts by domain
    with analytics._connect() as connection:
        doc_rows = connection.execute(
            "SELECT domain, COUNT(*) as count FROM document_domains GROUP BY domain"
        ).fetchall()
        doc_counts = {row["domain"] or "unclassified": row["count"] for row in doc_rows}

    # Build response
    domain_analytics = []
    for domain, data in domain_data.items():
        mean_confidence = (
            sum(data["confidence_scores"]) / len(data["confidence_scores"])
            if data["confidence_scores"]
            else None
        )

        # Get knowledge gaps for this domain
        gaps = gap_detector.detect_knowledge_gaps(domain=domain, refresh=False)

        domain_analytics.append(
            DomainAnalytics(
                domain=domain,
                document_count=doc_counts.get(domain, 0),
                query_volume=data["query_volume"],
                resolution_outcomes=data["resolution_outcomes"],
                mean_confidence=mean_confidence,
                knowledge_gaps=len(gaps),
            )
        )

    # Sort by query volume
    domain_analytics.sort(key=lambda x: x.query_volume, reverse=True)

    return domain_analytics


def _build_activity_trend(events: List[dict], days: int = 7) -> List[dict]:
    """Build query activity trend for the last N days."""
    trend = []
    for i in range(days):
        date = datetime.now() - timedelta(days=days - i - 1)
        date_str = date.strftime("%Y-%m-%d")

        count = sum(
            1 for e in events
            if e["timestamp"] and e["timestamp"].startswith(date_str)
        )

        trend.append({"date": date_str, "count": count})

    return trend


def _build_confidence_trend(events: List[dict], days: int = 7) -> List[dict]:
    """Build confidence trend for the last N days."""
    trend = []
    for i in range(days):
        date = datetime.now() - timedelta(days=days - i - 1)
        date_str = date.strftime("%Y-%m-%d")

        scores = [
            e["numeric_confidence_score"]
            for e in events
            if e["timestamp"]
            and e["timestamp"].startswith(date_str)
            and e["numeric_confidence_score"] is not None
        ]

        avg_score = sum(scores) / len(scores) if scores else None

        trend.append({"date": date_str, "mean_confidence": avg_score})

    return trend