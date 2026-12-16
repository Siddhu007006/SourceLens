"""Query theme and frequency analysis for M4.1 analytics.

Identifies frequently asked questions, recurring query themes, and common topics.
Uses existing embedding functionality for semantic grouping where appropriate.
"""
import logging
from typing import List, Dict, Any, Optional, Tuple
from collections import Counter
from datetime import datetime

from app.storage.analytics import AnalyticsStore

logger = logging.getLogger("app.analytics.theme_analysis")


class ThemeAnalyzer:
    """Analyzes query themes and frequency patterns."""

    def __init__(self, analytics_store: Optional[AnalyticsStore] = None) -> None:
        self.analytics = analytics_store or AnalyticsStore()

    def get_frequent_queries(
        self,
        limit: int = 20,
        domain: Optional[str] = None,
        min_frequency: int = 2,
    ) -> List[Dict[str, Any]]:
        """
        Get exact duplicate queries (same text).

        These are precise repeats of the same question.
        """
        return self.analytics.get_frequent_queries(
            limit=limit,
            domain=domain,
            min_frequency=min_frequency,
        )

    def get_query_themes(
        self,
        limit: int = 15,
        domain: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """
        Get recurring query themes using simple keyword-based clustering.

        For a production system, this would use embedding-based semantic clustering.
        For M4.1, we use a simpler approach based on common words and patterns.
        """
        events = self.analytics.get_query_events(limit=500, domain=domain)

        if not events:
            return []

        # Extract normalized queries (lowercase, remove common stopwords)
        queries = []
        for event in events:
            normalized = self._normalize_query(event["original_query"])
            if normalized:
                queries.append({
                    "original": event["original_query"],
                    "normalized": normalized,
                    "timestamp": event["timestamp"],
                    "event_id": event["event_id"],
                    "domain": event["knowledge_domain"],
                })

        # Cluster by keyword overlap
        themes = self._cluster_by_keywords(queries, min_cluster_size=2)

        # Sort by cluster size
        themes.sort(key=lambda x: x["query_count"], reverse=True)

        return themes[:limit]

    def _normalize_query(self, query: str) -> str:
        """Normalize a query for clustering."""
        # Simple normalization: lowercase, remove punctuation, remove common stopwords
        stopwords = {
            "the", "a", "an", "is", "are", "was", "were", "be", "been", "being",
            "have", "has", "had", "do", "does", "did", "will", "would", "could",
            "should", "may", "might", "must", "can", "what", "how", "why", "when",
            "where", "who", "which", "that", "this", "these", "those", "to", "for",
            "in", "on", "at", "by", "with", "from", "as", "of", "and", "or", "but",
        }

        # Convert to lowercase and remove punctuation
        normalized = query.lower()
        for char in ".,!?;:'\"()[]{}":
            normalized = normalized.replace(char, " ")

        # Split into words and filter stopwords
        words = [
            word for word in normalized.split()
            if word and word not in stopwords and len(word) > 2
        ]

        return " ".join(sorted(words))  # Sort for consistent grouping

    def _cluster_by_keywords(
        self,
        queries: List[Dict[str, Any]],
        min_cluster_size: int = 2,
    ) -> List[Dict[str, Any]]:
        """Cluster queries by keyword overlap."""
        if not queries:
            return []

        # Create clusters based on word overlap
        clusters: List[Dict[str, Any]] = []
        assigned: set = set()

        for i, q1 in enumerate(queries):
            if i in assigned:
                continue

            cluster = {
                "theme_name": self._extract_theme_name(q1["original"]),
                "queries": [q1],
                "domain": q1["domain"],
                "first_occurrence": q1["timestamp"],
                "latest_occurrence": q1["timestamp"],
                "query_count": 1,
                "sample_queries": [q1["original"]],
            }
            assigned.add(i)

            # Find similar queries
            for j, q2 in enumerate(queries):
                if j in assigned:
                    continue

                # Check keyword overlap
                words1 = set(q1["normalized"].split())
                words2 = set(q2["normalized"].split())

                if words1 and words2:
                    overlap = len(words1 & words2)
                    union = len(words1 | words2)
                    similarity = overlap / union if union > 0 else 0

                    if similarity >= 0.4:  # 40% keyword overlap threshold
                        cluster["queries"].append(q2)
                        cluster["query_count"] += 1
                        if q2["timestamp"] < cluster["first_occurrence"]:
                            cluster["first_occurrence"] = q2["timestamp"]
                        if q2["timestamp"] > cluster["latest_occurrence"]:
                            cluster["latest_occurrence"] = q2["timestamp"]
                        if len(cluster["sample_queries"]) < 3:
                            cluster["sample_queries"].append(q2["original"])
                        assigned.add(j)

            if cluster["query_count"] >= min_cluster_size:
                clusters.append(cluster)

        return clusters

    def _extract_theme_name(self, query: str) -> str:
        """Extract a short theme name from a query."""
        # Take the first few meaningful words
        words = query.split()
        if len(words) <= 3:
            return query[:50]
        return " ".join(words[:3]) + "..."

    def get_common_topics(
        self,
        limit: int = 10,
        domain: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """
        Get commonly referenced topics based on word frequency.
        """
        events = self.analytics.get_query_events(limit=500, domain=domain)

        if not events:
            return []

        # Count word frequencies
        word_counter = Counter()
        for event in events:
            normalized = self._normalize_query(event["original_query"])
            for word in normalized.split():
                word_counter[word] += 1

        # Get most common words
        common_words = word_counter.most_common(limit)

        return [
            {
                "topic": word,
                "frequency": count,
                "domain": domain,
            }
            for word, count in common_words
        ]

    def get_clarification_patterns(
        self,
        limit: int = 10,
        domain: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """
        Get patterns in clarification requirements.
        """
        events = self.analytics.get_query_events(
            limit=500,
            domain=domain,
            resolution_status="clarification_required",
        )

        if not events:
            return []

        # Group by normalized query
        from collections import defaultdict
        clarification_groups = defaultdict(list)

        for event in events:
            normalized = self._normalize_query(event["original_query"])
            clarification_groups[normalized].append(event)

        # Sort by frequency
        sorted_groups = sorted(
            clarification_groups.items(),
            key=lambda x: len(x[1]),
            reverse=True,
        )

        return [
            {
                "theme": self._extract_theme_name(group[0]),
                "frequency": len(group[1]),
                "first_occurrence": min(e["timestamp"] for e in group[1]),
                "latest_occurrence": max(e["timestamp"] for e in group[1]),
                "sample_query": group[1][0]["original_query"],
                "domain": domain,
            }
            for _, group in sorted_groups[:limit]
        ]

    def get_low_confidence_patterns(
        self,
        limit: int = 10,
        domain: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """
        Get patterns in low-confidence responses.
        """
        events = self.analytics.get_query_events(
            limit=500,
            domain=domain,
            resolution_status="low_confidence",
        )

        if not events:
            return []

        # Group by normalized query
        from collections import defaultdict
        low_conf_groups = defaultdict(list)

        for event in events:
            normalized = self._normalize_query(event["original_query"])
            low_conf_groups[normalized].append(event)

        # Sort by frequency
        sorted_groups = sorted(
            low_conf_groups.items(),
            key=lambda x: len(x[1]),
            reverse=True,
        )

        return [
            {
                "theme": self._extract_theme_name(group[0]),
                "frequency": len(group[1]),
                "first_occurrence": min(e["timestamp"] for e in group[1]),
                "latest_occurrence": max(e["timestamp"] for e in group[1]),
                "sample_query": group[1][0]["original_query"],
                "domain": domain,
            }
            for _, group in sorted_groups[:limit]
        ]