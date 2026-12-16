"""Knowledge gap detection for M4.1 analytics.

Identifies potential missing or insufficient knowledge-base coverage by analyzing
repeated queries and associated resolution outcomes.
"""
import logging
import uuid
from typing import List, Dict, Any, Optional
from datetime import datetime, timezone

from app.storage.analytics import AnalyticsStore
from app.analytics.resolution import ResolutionStatus, is_knowledge_gap_candidate
from app.analytics.theme_analysis import ThemeAnalyzer

logger = logging.getLogger("app.analytics.knowledge_gap")


class KnowledgeGapDetector:
    """Detects potential knowledge gaps from query analytics."""

    # Configurable detection criteria
    DEFAULT_FREQUENCY_THRESHOLD = 3  # Minimum occurrences to consider
    DEFAULT_CONFIDENCE_THRESHOLD = 0.4  # Numeric confidence below which is considered weak
    DEFAULT_INSUFFICIENT_RATIO = 0.5  # Ratio of insufficient outcomes to flag

    def __init__(
        self,
        analytics_store: Optional[AnalyticsStore] = None,
        theme_analyzer: Optional[ThemeAnalyzer] = None,
        frequency_threshold: int = DEFAULT_FREQUENCY_THRESHOLD,
        confidence_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
    ) -> None:
        self.analytics = analytics_store or AnalyticsStore()
        self.theme_analyzer = theme_analyzer or ThemeAnalyzer(self.analytics)
        self.frequency_threshold = frequency_threshold
        self.confidence_threshold = confidence_threshold

    def detect_knowledge_gaps(
        self,
        domain: Optional[str] = None,
        refresh: bool = False,
    ) -> List[Dict[str, Any]]:
        """
        Detect potential knowledge gaps from query analytics.

        Uses documented, configurable detection criteria to identify patterns that may
        indicate missing information in the knowledge base.

        Does NOT claim confirmed knowledge gaps - these are potential gaps requiring
        human review.

        Args:
            domain: Optional domain filter
            refresh: Whether to re-run detection (otherwise returns cached results)

        Returns:
            List of potential knowledge gaps with explanation
        """
        # If not refreshing, return existing gaps from storage
        if not refresh:
            return self._get_cached_gaps(domain)

        # Run fresh detection
        gaps = self._run_detection(domain)

        # Store results
        self._store_gaps(gaps)

        return gaps

    def _run_detection(self, domain: Optional[str] = None) -> List[Dict[str, Any]]:
        """Run the actual gap detection algorithm."""
        gaps = []

        # Get frequent queries and themes
        frequent_queries = self.theme_analyzer.get_frequent_queries(
            limit=50,
            domain=domain,
            min_frequency=self.frequency_threshold,
        )

        themes = self.theme_analyzer.get_query_themes(limit=20, domain=domain)

        # Analyze each frequent query/theme for gap patterns
        for fq in frequent_queries:
            gap = self._analyze_frequent_query(fq, domain)
            if gap:
                gaps.append(gap)

        for theme in themes:
            gap = self._analyze_theme(theme, domain)
            if gap:
                gaps.append(gap)

        # Analyze insufficient evidence patterns
        insufficient_patterns = self._analyze_insufficient_patterns(domain)
        gaps.extend(insufficient_patterns)

        # Deduplicate by topic
        seen_topics = set()
        unique_gaps = []
        for gap in gaps:
            topic_key = f"{gap['topic']}_{gap.get('knowledge_domain', 'all')}"
            if topic_key not in seen_topics:
                seen_topics.add(topic_key)
                unique_gaps.append(gap)

        return unique_gaps

    def _analyze_frequent_query(
        self,
        frequent_query: Dict[str, Any],
        domain: Optional[str],
    ) -> Optional[Dict[str, Any]]:
        """Analyze a frequently asked query for gap indicators."""
        query_text = frequent_query["original_query"]

        # Get all events for this query
        events = self.analytics.get_query_events(
            limit=100,
            domain=domain,
        )
        matching_events = [
            e for e in events
            if e["original_query"] == query_text
        ]

        if not matching_events:
            return None

        # Count resolution outcomes
        outcome_counts = {}
        for event in matching_events:
            status = event["resolution_status"]
            outcome_counts[status] = outcome_counts.get(status, 0) + 1

        total = len(matching_events)

        # Check if gap pattern exists
        gap_indicators = [
            ResolutionStatus.INSUFFICIENT_EVIDENCE,
            ResolutionStatus.UNANSWERED,
            ResolutionStatus.LOW_CONFIDENCE,
        ]

        gap_count = sum(
            outcome_counts.get(status.value, 0)
            for status in gap_indicators
        )

        gap_ratio = gap_count / total if total > 0 else 0

        # Require at least 50% of occurrences to be gap indicators
        if gap_ratio < self.DEFAULT_INSUFFICIENT_RATIO:
            return None

        # Calculate average retrieval relevance
        retrieval_scores = []
        for event in matching_events:
            if event.get("retrieval_scores"):
                retrieval_scores.extend(event["retrieval_scores"])

        avg_retrieval = (
            sum(retrieval_scores) / len(retrieval_scores)
            if retrieval_scores
            else None
        )

        # Check if there are supporting documents
        supporting_docs = len(set(
            e.get("references", {}).get("document_ids", [])
            for e in matching_events
            if e.get("references")
        ))

        # Generate explanation
        explanation_parts = []
        if outcome_counts.get(ResolutionStatus.INSUFFICIENT_EVIDENCE.value, 0) > 0:
            explanation_parts.append(
                f"{outcome_counts[ResolutionStatus.INSUFFICIENT_EVIDENCE.value]} occurrences with insufficient evidence"
            )
        if outcome_counts.get(ResolutionStatus.UNANSWERED.value, 0) > 0:
            explanation_parts.append(
                f"{outcome_counts[ResolutionStatus.UNANSWERED.value]} occurrences unanswered"
            )
        if outcome_counts.get(ResolutionStatus.LOW_CONFIDENCE.value, 0) > 0:
            explanation_parts.append(
                f"{outcome_counts[ResolutionStatus.LOW_CONFIDENCE.value]} occurrences with low confidence"
            )

        explanation = "; ".join(explanation_parts) + f" out of {total} total occurrences."

        if avg_retrieval is not None and avg_retrieval < 0.5:
            explanation += f" Average retrieval similarity is low ({avg_retrieval:.2f})."

        return {
            "gap_id": str(uuid.uuid4()),
            "topic": query_text[:100],
            "knowledge_domain": domain,
            "query_frequency": total,
            "insufficient_evidence_count": outcome_counts.get(
                ResolutionStatus.INSUFFICIENT_EVIDENCE.value, 0
            ),
            "low_confidence_count": outcome_counts.get(
                ResolutionStatus.LOW_CONFIDENCE.value, 0
            ),
            "retrieval_relevance_avg": avg_retrieval,
            "supporting_documents": supporting_docs,
            "first_occurrence": frequent_query["first_occurrence"],
            "latest_occurrence": frequent_query["latest_occurrence"],
            "detection_timestamp": datetime.now(timezone.utc).isoformat(),
            "explanation": explanation,
            "query_references": [
                {
                    "event_id": e["event_id"],
                    "conversation_id": e["conversation_id"],
                    "timestamp": e["timestamp"],
                }
                for e in matching_events[:5]  # Limit to 5 references
            ],
            "confidence_threshold": self.confidence_threshold,
            "frequency_threshold": self.frequency_threshold,
        }

    def _analyze_theme(
        self,
        theme: Dict[str, Any],
        domain: Optional[str],
    ) -> Optional[Dict[str, Any]]:
        """Analyze a query theme for gap indicators."""
        if theme["query_count"] < self.frequency_threshold:
            return None

        # Get events for this theme's queries
        sample_queries = theme.get("sample_queries", [])
        if not sample_queries:
            return None

        # Get resolution outcomes for theme queries
        events = self.analytics.get_query_events(limit=200, domain=domain)
        theme_events = [
            e for e in events
            if any(sq in e["original_query"] for sq in sample_queries[:3])
        ]

        if not theme_events:
            return None

        # Similar analysis to frequent queries
        outcome_counts = {}
        for event in theme_events:
            status = event["resolution_status"]
            outcome_counts[status] = outcome_counts.get(status, 0) + 1

        total = len(theme_events)

        gap_indicators = [
            ResolutionStatus.INSUFFICIENT_EVIDENCE,
            ResolutionStatus.UNANSWERED,
            ResolutionStatus.LOW_CONFIDENCE,
        ]

        gap_count = sum(
            outcome_counts.get(status.value, 0)
            for status in gap_indicators
        )

        gap_ratio = gap_count / total if total > 0 else 0

        if gap_ratio < self.DEFAULT_INSUFFICIENT_RATIO:
            return None

        explanation = (
            f"Theme '{theme['theme_name']}' has {gap_count} unsuccessful "
            f"resolutions out of {total} total occurrences across related queries."
        )

        return {
            "gap_id": str(uuid.uuid4()),
            "topic": theme["theme_name"],
            "knowledge_domain": domain,
            "query_frequency": theme["query_count"],
            "insufficient_evidence_count": outcome_counts.get(
                ResolutionStatus.INSUFFICIENT_EVIDENCE.value, 0
            ),
            "low_confidence_count": outcome_counts.get(
                ResolutionStatus.LOW_CONFIDENCE.value, 0
            ),
            "retrieval_relevance_avg": None,  # Not calculated for themes
            "supporting_documents": 0,  # Not calculated for themes
            "first_occurrence": theme["first_occurrence"],
            "latest_occurrence": theme["latest_occurrence"],
            "detection_timestamp": datetime.now(timezone.utc).isoformat(),
            "explanation": explanation,
            "query_references": [
                {
                    "event_id": e["event_id"],
                    "conversation_id": e["conversation_id"],
                    "timestamp": e["timestamp"],
                }
                for e in theme_events[:5]
            ],
            "confidence_threshold": self.confidence_threshold,
            "frequency_threshold": self.frequency_threshold,
        }

    def _analyze_insufficient_patterns(
        self,
        domain: Optional[str],
    ) -> List[Dict[str, Any]]:
        """Analyze patterns of insufficient evidence queries."""
        # Get queries with insufficient evidence
        insufficient_events = self.analytics.get_query_events(
            limit=200,
            domain=domain,
            resolution_status="insufficient_evidence",
        )

        if not insufficient_events:
            return []

        # Group by normalized query
        from collections import defaultdict
        groups = defaultdict(list)

        for event in insufficient_events:
            # Simple normalization: lowercase first few words
            words = event["original_query"].lower().split()[:3]
            key = " ".join(words)
            groups[key].append(event)

        # Filter by frequency
        frequent_insufficient = [
            (key, events)
            for key, events in groups.items()
            if len(events) >= self.frequency_threshold
        ]

        gaps = []
        for key, events in frequent_insufficient:
            explanation = (
                f"Query pattern '{key}...' resulted in insufficient evidence "
                f"{len(events)} times, indicating potential missing information."
            )

            gaps.append({
                "gap_id": str(uuid.uuid4()),
                "topic": key,
                "knowledge_domain": domain,
                "query_frequency": len(events),
                "insufficient_evidence_count": len(events),
                "low_confidence_count": 0,
                "retrieval_relevance_avg": None,
                "supporting_documents": 0,
                "first_occurrence": min(e["timestamp"] for e in events),
                "latest_occurrence": max(e["timestamp"] for e in events),
                "detection_timestamp": datetime.now(timezone.utc).isoformat(),
                "explanation": explanation,
                "query_references": [
                    {
                        "event_id": e["event_id"],
                        "conversation_id": e["conversation_id"],
                        "timestamp": e["timestamp"],
                    }
                    for e in events[:5]
                ],
                "confidence_threshold": self.confidence_threshold,
                "frequency_threshold": self.frequency_threshold,
            })

        return gaps

    def _get_cached_gaps(self, domain: Optional[str]) -> List[Dict[str, Any]]:
        """Get previously detected gaps from storage."""
        with self.analytics._connect() as connection:
            query = "SELECT * FROM knowledge_gaps WHERE 1=1"
            params = []

            if domain:
                query += " AND knowledge_domain = ?"
                params.append(domain)

            query += " ORDER BY detection_timestamp DESC"

            rows = connection.execute(query, params).fetchall()

            gaps = []
            for row in rows:
                gap = dict(row)
                if gap["query_references_json"]:
                    gap["query_references"] = json.loads(gap["query_references_json"])
                gap.pop("query_references_json", None)
                gaps.append(gap)

            return gaps

    def _store_gaps(self, gaps: List[Dict[str, Any]]) -> None:
        """Store detected gaps in the database."""
        import json

        with self.analytics._connect() as connection:
            timestamp = datetime.now(timezone.utc).isoformat()

            for gap in gaps:
                connection.execute(
                    """INSERT OR REPLACE INTO knowledge_gaps (
                        gap_id, topic, knowledge_domain, query_frequency,
                        insufficient_evidence_count, low_confidence_count,
                        retrieval_relevance_avg, supporting_documents,
                        first_occurrence, latest_occurrence, detection_timestamp,
                        explanation, query_references_json, confidence_threshold, frequency_threshold
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                    (
                        gap["gap_id"],
                        gap["topic"],
                        gap["knowledge_domain"],
                        gap["query_frequency"],
                        gap["insufficient_evidence_count"],
                        gap["low_confidence_count"],
                        gap["retrieval_relevance_avg"],
                        gap["supporting_documents"],
                        gap["first_occurrence"],
                        gap["latest_occurrence"],
                        gap["detection_timestamp"],
                        gap["explanation"],
                        json.dumps(gap["query_references"]),
                        gap["confidence_threshold"],
                        gap["frequency_threshold"],
                    )
                )