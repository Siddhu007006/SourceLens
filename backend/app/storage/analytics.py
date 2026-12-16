"""Persistent query analytics storage.

Separate from conversation storage to avoid polluting the primary knowledge-base records.
Stores query execution events, resolution outcomes, and derived analytics for knowledge gap detection.
"""
import json
import logging
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional, List, Dict, Any

from app.core.config import settings

logger = logging.getLogger("app.storage.analytics")


class AnalyticsStore:
    """Manages query analytics persistence for M4.1."""

    def __init__(self, database_path: str | Path | None = None) -> None:
        if database_path is None:
            self.database_path = Path(settings.storage_dir) / "analytics.sqlite3"
        else:
            self.database_path = Path(database_path)
        self.database_path.parent.mkdir(parents=True, exist_ok=True)
        self._initialize()

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.database_path, timeout=10)
        connection.row_factory = sqlite3.Row
        return connection

    def _initialize(self) -> None:
        """Initialize analytics storage schemas."""
        with self._connect() as connection:
            # Query execution events table
            connection.execute(
                """CREATE TABLE IF NOT EXISTS query_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    event_id TEXT UNIQUE NOT NULL,
                    conversation_id TEXT,
                    turn_index INTEGER,
                    original_query TEXT NOT NULL,
                    refined_query TEXT,
                    timestamp TEXT NOT NULL,
                    knowledge_domain TEXT,
                    query_type TEXT,
                    classification_confidence REAL,
                    resolution_path TEXT,
                    clarification_required INTEGER DEFAULT 0,
                    clarification_outcome TEXT,
                    document_scope_json TEXT,
                    retrieved_count INTEGER DEFAULT 0,
                    reranked_count INTEGER DEFAULT 0,
                    selected_count INTEGER DEFAULT 0,
                    cited_count INTEGER DEFAULT 0,
                    retrieval_scores_json TEXT,
                    confidence_level TEXT,
                    numeric_confidence_score REAL,
                    grounding_status TEXT,
                    resolution_status TEXT NOT NULL,
                    processing_duration_ms REAL,
                    retrieval_retry_count INTEGER DEFAULT 0,
                    query_rewrite_applied INTEGER DEFAULT 0,
                    failure_category TEXT,
                    references_json TEXT
                )"""
            )
            connection.execute(
                "CREATE INDEX IF NOT EXISTS idx_query_events_timestamp ON query_events(timestamp DESC)"
            )
            connection.execute(
                "CREATE INDEX IF NOT EXISTS idx_query_events_conversation ON query_events(conversation_id)"
            )
            connection.execute(
                "CREATE INDEX IF NOT EXISTS idx_query_events_domain ON query_events(knowledge_domain)"
            )
            connection.execute(
                "CREATE INDEX IF NOT EXISTS idx_query_events_resolution ON query_events(resolution_status)"
            )
            connection.execute(
                "CREATE INDEX IF NOT EXISTS idx_query_events_outcome ON query_events(resolution_status, timestamp DESC)"
            )

            # Document domain association table
            connection.execute(
                """CREATE TABLE IF NOT EXISTS document_domains (
                    document_id TEXT PRIMARY KEY,
                    domain TEXT,
                    updated_at TEXT NOT NULL
                )"""
            )
            connection.execute(
                "CREATE INDEX IF NOT EXISTS idx_document_domains ON document_domains(domain)"
            )

            # Knowledge gap detection results table
            connection.execute(
                """CREATE TABLE IF NOT EXISTS knowledge_gaps (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    gap_id TEXT UNIQUE NOT NULL,
                    topic TEXT NOT NULL,
                    knowledge_domain TEXT,
                    query_frequency INTEGER DEFAULT 0,
                    insufficient_evidence_count INTEGER DEFAULT 0,
                    low_confidence_count INTEGER DEFAULT 0,
                    retrieval_relevance_avg REAL,
                    supporting_documents INTEGER DEFAULT 0,
                    first_occurrence TEXT,
                    latest_occurrence TEXT,
                    detection_timestamp TEXT NOT NULL,
                    explanation TEXT,
                    query_references_json TEXT,
                    confidence_threshold REAL DEFAULT 0.4,
                    frequency_threshold INTEGER DEFAULT 3
                )"""
            )
            connection.execute(
                "CREATE INDEX IF NOT EXISTS idx_knowledge_gaps_domain ON knowledge_gaps(knowledge_domain)"
            )
            connection.execute(
                "CREATE INDEX IF NOT EXISTS idx_knowledge_gaps_detection ON knowledge_gaps(detection_timestamp DESC)"
            )

            # Query theme clustering table
            connection.execute(
                """CREATE TABLE IF NOT EXISTS query_themes (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    theme_id TEXT UNIQUE NOT NULL,
                    theme_name TEXT NOT NULL,
                    knowledge_domain TEXT,
                    cluster_center_embedding BLOB,
                    query_count INTEGER DEFAULT 0,
                    first_occurrence TEXT,
                    latest_occurrence TEXT,
                    updated_at TEXT NOT NULL
                )"""
            )
            connection.execute(
                "CREATE INDEX IF NOT EXISTS idx_query_themes_domain ON query_themes(knowledge_domain)"
            )

            # Theme-to-query mapping
            connection.execute(
                """CREATE TABLE IF NOT EXISTS theme_queries (
                    theme_id TEXT NOT NULL,
                    event_id TEXT NOT NULL,
                    similarity_score REAL,
                    PRIMARY KEY (theme_id, event_id)
                )"""
            )
            connection.execute(
                "CREATE INDEX IF NOT EXISTS idx_theme_queries_event ON theme_queries(event_id)"
            )

    def record_query_event(
        self,
        event_id: str,
        conversation_id: Optional[str],
        turn_index: Optional[int],
        original_query: str,
        refined_query: Optional[str],
        knowledge_domain: Optional[str],
        query_type: Optional[str],
        classification_confidence: Optional[float],
        resolution_path: Optional[str],
        clarification_required: bool,
        clarification_outcome: Optional[str],
        document_scope: Optional[Dict[str, Any]],
        retrieved_count: int,
        reranked_count: int,
        selected_count: int,
        cited_count: int,
        retrieval_scores: Optional[List[float]],
        confidence_level: Optional[str],
        numeric_confidence_score: Optional[float],
        grounding_status: Optional[str],
        resolution_status: str,
        processing_duration_ms: Optional[float],
        retrieval_retry_count: int,
        query_rewrite_applied: bool,
        failure_category: Optional[str],
        references: Optional[Dict[str, Any]],
    ) -> bool:
        """Record a single query execution event."""
        timestamp = datetime.now(timezone.utc).isoformat()

        try:
            with self._connect() as connection:
                connection.execute(
                    """INSERT OR IGNORE INTO query_events (
                        event_id, conversation_id, turn_index, original_query, refined_query,
                        timestamp, knowledge_domain, query_type, classification_confidence,
                        resolution_path, clarification_required, clarification_outcome,
                        document_scope_json, retrieved_count, reranked_count, selected_count,
                        cited_count, retrieval_scores_json, confidence_level, numeric_confidence_score,
                        grounding_status, resolution_status, processing_duration_ms,
                        retrieval_retry_count, query_rewrite_applied, failure_category, references_json
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                    (
                        event_id,
                        conversation_id,
                        turn_index,
                        original_query,
                        refined_query,
                        timestamp,
                        knowledge_domain,
                        query_type,
                        classification_confidence,
                        resolution_path,
                        1 if clarification_required else 0,
                        clarification_outcome,
                        json.dumps(document_scope) if document_scope else None,
                        retrieved_count,
                        reranked_count,
                        selected_count,
                        cited_count,
                        json.dumps(retrieval_scores) if retrieval_scores else None,
                        confidence_level,
                        numeric_confidence_score,
                        grounding_status,
                        resolution_status,
                        processing_duration_ms,
                        retrieval_retry_count,
                        1 if query_rewrite_applied else 0,
                        failure_category,
                        json.dumps(references) if references else None,
                    )
                )
                return True
        except Exception as exc:
            logger.error(f"Failed to record query event {event_id}: {exc}")
            return False

    def set_document_domain(self, document_id: str, domain: Optional[str]) -> bool:
        """Set or update the knowledge domain for a document."""
        timestamp = datetime.now(timezone.utc).isoformat()

        try:
            with self._connect() as connection:
                if domain is None:
                    connection.execute(
                        "DELETE FROM document_domains WHERE document_id = ?",
                        (document_id,)
                    )
                else:
                    connection.execute(
                        """INSERT OR REPLACE INTO document_domains (document_id, domain, updated_at)
                           VALUES (?, ?, ?)""",
                        (document_id, domain, timestamp)
                    )
                return True
        except Exception as exc:
            logger.error(f"Failed to set document domain for {document_id}: {exc}")
            return False

    def get_document_domain(self, document_id: str) -> Optional[str]:
        """Get the knowledge domain for a document."""
        with self._connect() as connection:
            row = connection.execute(
                "SELECT domain FROM document_domains WHERE document_id = ?",
                (document_id,)
            ).fetchone()
            return row["domain"] if row else None

    def get_query_events(
        self,
        limit: int = 100,
        offset: int = 0,
        domain: Optional[str] = None,
        resolution_status: Optional[str] = None,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """Retrieve query events with optional filters."""
        with self._connect() as connection:
            query = "SELECT * FROM query_events WHERE 1=1"
            params = []

            if domain:
                query += " AND knowledge_domain = ?"
                params.append(domain)

            if resolution_status:
                query += " AND resolution_status = ?"
                params.append(resolution_status)

            if start_date:
                query += " AND timestamp >= ?"
                params.append(start_date)

            if end_date:
                query += " AND timestamp <= ?"
                params.append(end_date)

            query += " ORDER BY timestamp DESC LIMIT ? OFFSET ?"
            params.extend([limit, offset])

            rows = connection.execute(query, params).fetchall()

            events = []
            for row in rows:
                event = dict(row)
                # Parse JSON fields
                if event["document_scope_json"]:
                    event["document_scope"] = json.loads(event["document_scope_json"])
                if event["retrieval_scores_json"]:
                    event["retrieval_scores"] = json.loads(event["retrieval_scores_json"])
                if event["references_json"]:
                    event["references"] = json.loads(event["references_json"])
                # Remove raw JSON fields
                event.pop("document_scope_json", None)
                event.pop("retrieval_scores_json", None)
                event.pop("references_json", None)
                events.append(event)

            return events

    def get_resolution_statistics(
        self,
        domain: Optional[str] = None,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Get aggregated resolution statistics."""
        with self._connect() as connection:
            query = "SELECT resolution_status, COUNT(*) as count FROM query_events WHERE 1=1"
            params = []

            if domain:
                query += " AND knowledge_domain = ?"
                params.append(domain)

            if start_date:
                query += " AND timestamp >= ?"
                params.append(start_date)

            if end_date:
                query += " AND timestamp <= ?"
                params.append(end_date)

            query += " GROUP BY resolution_status"

            rows = connection.execute(query, params).fetchall()

            return {row["resolution_status"]: row["count"] for row in rows}

    def get_frequent_queries(
        self,
        limit: int = 20,
        domain: Optional[str] = None,
        min_frequency: int = 2,
    ) -> List[Dict[str, Any]]:
        """Get most frequently asked queries."""
        with self._connect() as connection:
            query = """
                SELECT original_query, knowledge_domain, COUNT(*) as frequency,
                       MIN(timestamp) as first_occurrence, MAX(timestamp) as latest_occurrence
                FROM query_events WHERE 1=1
            """
            params = []

            if domain:
                query += " AND knowledge_domain = ?"
                params.append(domain)

            query += " GROUP BY original_query, knowledge_domain HAVING COUNT(*) >= ? ORDER BY frequency DESC LIMIT ?"
            params.extend([min_frequency, limit])

            rows = connection.execute(query, params).fetchall()

            return [dict(row) for row in rows]

    def cleanup_orphaned_references(self, document_ids: List[str]) -> int:
        """Clean up analytics references to deleted documents without removing the analytics records."""
        # Analytics should remain even if documents are deleted
        # This method is a no-op - we preserve analytics for historical analysis
        return 0