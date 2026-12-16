"""M3.1.1 Persistent Clarification State Storage.

This module provides SQLite-backed storage for clarification states with:
  - Conversation isolation (strict session boundaries)
  - Restart persistence (survives application restarts)
  - Multiple clarification turns (accumulating responses)
  - State transitions (pending → resolved/cancelled/expired)
  - Atomic operations (consistent state updates)

Storage Schema:
  - conversation_id: Primary key (one clarification per conversation)
  - original_query: Initial user query
  - refined_query: Current refined query (updated with each response)
  - document_ids: JSON array of document IDs (scope)
  - requirements: JSON array of ClarificationRequirement objects
  - clarification_question: Current clarification question
  - clarification_responses: JSON array of user responses
  - turn_count: Number of clarification turns
  - status: pending/resolved/cancelled/expired
  - created_at, updated_at: ISO timestamps
"""
import json
import logging
import sqlite3
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Optional

from app.core.config import settings

logger = logging.getLogger("app.storage.clarification_state")


class ClarificationStatus(str, Enum):
    """State transitions for clarification lifecycle."""
    PENDING = "pending"
    RESOLVED = "resolved"
    CANCELLED = "cancelled"
    EXPIRED = "expired"


@dataclass
class ClarificationRequirement:
    """Single clarification requirement."""
    aspect: str  # What needs clarification (e.g., "time_period", "product_line")
    question: str  # Question to ask user
    resolved: bool = False
    response: Optional[str] = None


@dataclass
class ClarificationState:
    """Complete clarification state for a conversation."""
    conversation_id: str
    original_query: str
    refined_query: str = ""
    document_ids: list[str] = field(default_factory=list)
    requirements: list[ClarificationRequirement] = field(default_factory=list)
    clarification_question: str = ""
    clarification_responses: list[str] = field(default_factory=list)
    turn_count: int = 0
    status: ClarificationStatus = ClarificationStatus.PENDING
    created_at: Optional[str] = None
    updated_at: Optional[str] = None


class ClarificationStateStore:
    """SQLite-backed storage for clarification states."""

    def __init__(self, database_path: str | Path | None = None) -> None:
        if database_path is None:
            database_path = Path(settings.storage_dir) / "clarification_states.sqlite3"
        self.database_path = Path(database_path)
        self.database_path.parent.mkdir(parents=True, exist_ok=True)
        self._initialize()

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.database_path, timeout=10)
        connection.row_factory = sqlite3.Row
        return connection

    def _initialize(self) -> None:
        """Initialize clarification state storage schema."""
        with self._connect() as connection:
            connection.execute(
                """CREATE TABLE IF NOT EXISTS clarification_states (
                    conversation_id TEXT PRIMARY KEY,
                    original_query TEXT NOT NULL,
                    refined_query TEXT NOT NULL DEFAULT '',
                    document_ids TEXT NOT NULL DEFAULT '[]',
                    requirements TEXT NOT NULL DEFAULT '[]',
                    clarification_question TEXT NOT NULL DEFAULT '',
                    clarification_responses TEXT NOT NULL DEFAULT '[]',
                    turn_count INTEGER NOT NULL DEFAULT 0,
                    status TEXT NOT NULL DEFAULT 'pending' CHECK(status IN ('pending', 'resolved', 'cancelled', 'expired')),
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )"""
            )
            connection.execute(
                "CREATE INDEX IF NOT EXISTS idx_clarification_status ON clarification_states(status)"
            )
            connection.execute(
                "CREATE INDEX IF NOT EXISTS idx_clarification_updated ON clarification_states(updated_at)"
            )
        logger.debug(f"Initialized clarification state storage at {self.database_path}")

    def create(self, state: ClarificationState) -> None:
        """Create a new clarification state.

        Args:
            state: ClarificationState to persist

        Raises:
            sqlite3.IntegrityError: If conversation_id already exists
        """
        now = datetime.now(timezone.utc).isoformat()
        state.created_at = now
        state.updated_at = now

        requirements_json = json.dumps([
            {"aspect": req.aspect, "question": req.question, "resolved": req.resolved, "response": req.response}
            for req in state.requirements
        ])

        with self._connect() as connection:
            connection.execute(
                """INSERT INTO clarification_states
                   (conversation_id, original_query, refined_query, document_ids, requirements,
                    clarification_question, clarification_responses, turn_count, status, created_at, updated_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    state.conversation_id,
                    state.original_query,
                    state.refined_query,
                    json.dumps(state.document_ids),
                    requirements_json,
                    state.clarification_question,
                    json.dumps(state.clarification_responses),
                    state.turn_count,
                    state.status.value,
                    state.created_at,
                    state.updated_at,
                ),
            )
        logger.info(f"Created clarification state for conversation {state.conversation_id}")

    def start_episode(self, state: ClarificationState) -> None:
        """Start a pending episode, replacing only a terminal episode atomically."""
        now = datetime.now(timezone.utc).isoformat()
        state.created_at = state.updated_at = now
        requirements = json.dumps([
            {"aspect": r.aspect, "question": r.question, "resolved": r.resolved, "response": r.response}
            for r in state.requirements
        ])
        with self._connect() as connection:
            cursor = connection.execute(
                """INSERT INTO clarification_states
                   (conversation_id, original_query, refined_query, document_ids, requirements,
                    clarification_question, clarification_responses, turn_count, status, created_at, updated_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                   ON CONFLICT(conversation_id) DO UPDATE SET
                     original_query=excluded.original_query, refined_query=excluded.refined_query,
                     document_ids=excluded.document_ids, requirements=excluded.requirements,
                     clarification_question=excluded.clarification_question,
                     clarification_responses=excluded.clarification_responses, turn_count=excluded.turn_count,
                     status=excluded.status, created_at=excluded.created_at, updated_at=excluded.updated_at
                   WHERE clarification_states.status != 'pending'""",
                (state.conversation_id, state.original_query, state.refined_query,
                 json.dumps(state.document_ids), requirements, state.clarification_question,
                 json.dumps(state.clarification_responses), state.turn_count, state.status.value, now, now),
            )
            if cursor.rowcount != 1:
                raise ValueError("A clarification episode is already pending for this conversation")

    def load(self, conversation_id: str) -> Optional[ClarificationState]:
        """Load clarification state by conversation ID.

        Args:
            conversation_id: Session identifier

        Returns:
            ClarificationState or None if not found
        """
        with self._connect() as connection:
            row = connection.execute(
                "SELECT * FROM clarification_states WHERE conversation_id = ?",
                (conversation_id,),
            ).fetchone()

        if not row:
            return None

        # Deserialize requirements
        requirements_data = json.loads(row["requirements"])
        requirements = [
            ClarificationRequirement(
                aspect=req["aspect"],
                question=req["question"],
                resolved=req["resolved"],
                response=req["response"]
            )
            for req in requirements_data
        ]

        state = ClarificationState(
            conversation_id=row["conversation_id"],
            original_query=row["original_query"],
            refined_query=row["refined_query"],
            document_ids=json.loads(row["document_ids"]),
            requirements=requirements,
            clarification_question=row["clarification_question"],
            clarification_responses=json.loads(row["clarification_responses"]),
            turn_count=row["turn_count"],
            status=ClarificationStatus(row["status"]),
            created_at=row["created_at"],
            updated_at=row["updated_at"],
        )

        logger.debug(f"Loaded clarification state for conversation {conversation_id}")
        return state

    def update(self, state: ClarificationState) -> None:
        """Update existing clarification state.

        Args:
            state: Updated ClarificationState

        Raises:
            ValueError: If conversation_id does not exist
        """
        state.updated_at = datetime.now(timezone.utc).isoformat()

        requirements_json = json.dumps([
            {"aspect": req.aspect, "question": req.question, "resolved": req.resolved, "response": req.response}
            for req in state.requirements
        ])

        with self._connect() as connection:
            cursor = connection.execute(
                """UPDATE clarification_states
                   SET original_query = ?, refined_query = ?, document_ids = ?, requirements = ?,
                       clarification_question = ?, clarification_responses = ?, turn_count = ?,
                       status = ?, updated_at = ?
                   WHERE conversation_id = ?""",
                (
                    state.original_query,
                    state.refined_query,
                    json.dumps(state.document_ids),
                    requirements_json,
                    state.clarification_question,
                    json.dumps(state.clarification_responses),
                    state.turn_count,
                    state.status.value,
                    state.updated_at,
                    state.conversation_id,
                ),
            )
            if cursor.rowcount == 0:
                raise ValueError(f"No clarification state found for conversation {state.conversation_id}")

        logger.debug(f"Updated clarification state for conversation {state.conversation_id}")

    def add_clarification_response(
        self,
        conversation_id: str,
        response: str,
        refined_query: str
    ) -> None:
        """Add a clarification response and update refined query.

        Args:
            conversation_id: Session identifier
            response: User's clarification response
            refined_query: Updated refined query incorporating the response

        Raises:
            ValueError: If conversation_id does not exist or state not pending
        """
        state = self.load(conversation_id)
        if not state:
            raise ValueError(f"No clarification state found for conversation {conversation_id}")
        if state.status != ClarificationStatus.PENDING:
            raise ValueError(f"Cannot add response to {state.status.value} clarification")

        state.clarification_responses.append(response)
        state.refined_query = refined_query
        state.turn_count += 1

        self.update(state)
        logger.info(f"Added clarification response #{state.turn_count} for conversation {conversation_id}")

    def resolve(self, conversation_id: str) -> None:
        """Mark clarification as resolved.

        Args:
            conversation_id: Session identifier

        Raises:
            ValueError: If conversation_id does not exist
        """
        state = self.load(conversation_id)
        if not state:
            raise ValueError(f"No clarification state found for conversation {conversation_id}")

        state.status = ClarificationStatus.RESOLVED
        self.update(state)
        logger.info(f"Resolved clarification for conversation {conversation_id}")

    def cancel(self, conversation_id: str) -> None:
        """Mark clarification as cancelled.

        Args:
            conversation_id: Session identifier

        Raises:
            ValueError: If conversation_id does not exist
        """
        state = self.load(conversation_id)
        if not state:
            raise ValueError(f"No clarification state found for conversation {conversation_id}")

        state.status = ClarificationStatus.CANCELLED
        self.update(state)
        logger.info(f"Cancelled clarification for conversation {conversation_id}")

    def expire_stale(self, max_age_hours: int = 24) -> int:
        """Expire pending clarifications older than max_age_hours.

        Args:
            max_age_hours: Age threshold in hours

        Returns:
            Number of expired states
        """
        cutoff = datetime.now(timezone.utc).timestamp() - (max_age_hours * 3600)
        cutoff_iso = datetime.fromtimestamp(cutoff, timezone.utc).isoformat()

        with self._connect() as connection:
            cursor = connection.execute(
                """UPDATE clarification_states
                   SET status = ?, updated_at = ?
                   WHERE status = ? AND created_at < ?""",
                (ClarificationStatus.EXPIRED.value, datetime.now(timezone.utc).isoformat(),
                 ClarificationStatus.PENDING.value, cutoff_iso),
            )
            count = cursor.rowcount

        if count > 0:
            logger.info(f"Expired {count} stale clarification states")
        return count

    def clear(self, conversation_id: str) -> None:
        """Delete clarification state for a conversation.

        Args:
            conversation_id: Session identifier
        """
        with self._connect() as connection:
            connection.execute(
                "DELETE FROM clarification_states WHERE conversation_id = ?",
                (conversation_id,),
            )
        logger.info(f"Cleared clarification state for conversation {conversation_id}")

    def get_pending_count(self) -> int:
        """Count pending clarifications across all conversations."""
        with self._connect() as connection:
            row = connection.execute(
                "SELECT COUNT(*) as count FROM clarification_states WHERE status = ?",
                (ClarificationStatus.PENDING.value,),
            ).fetchone()
        return row["count"] if row else 0