"""Conversation metadata and history management.

Extends ConversationMemoryAgent with:
- Conversation listing and metadata
- Complete QueryResponse persistence for restoration
- Document-conversation associations
- Conversation lifecycle (create, rename, delete)
"""
import json
import logging
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from app.core.config import settings

logger = logging.getLogger("app.storage.conversation_manager")


class ConversationManager:
    """Manages conversation metadata and complete history persistence."""

    def __init__(self, database_path: str | Path | None = None) -> None:
        self.database_path = Path(database_path or settings.conversation_db_path)
        self.database_path.parent.mkdir(parents=True, exist_ok=True)
        self._initialize()

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.database_path, timeout=10)
        connection.row_factory = sqlite3.Row
        return connection

    def _initialize(self) -> None:
        """Initialize conversation metadata and response storage schemas."""
        with self._connect() as connection:
            # Conversation metadata table
            connection.execute(
                """CREATE TABLE IF NOT EXISTS conversation_metadata (
                    conversation_id TEXT PRIMARY KEY,
                    title TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    message_count INTEGER DEFAULT 0,
                    is_active INTEGER DEFAULT 0
                )"""
            )
            connection.execute(
                "CREATE INDEX IF NOT EXISTS idx_conversation_updated ON conversation_metadata(updated_at DESC)"
            )

            # Complete QueryResponse storage for conversation restoration
            connection.execute(
                """CREATE TABLE IF NOT EXISTS conversation_responses (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    conversation_id TEXT NOT NULL,
                    turn_index INTEGER NOT NULL,
                    question TEXT NOT NULL,
                    response_json TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    UNIQUE(conversation_id, turn_index)
                )"""
            )
            connection.execute(
                "CREATE INDEX IF NOT EXISTS idx_conversation_responses ON conversation_responses(conversation_id, turn_index)"
            )

    def create_or_update_metadata(
        self,
        conversation_id: str,
        title: Optional[str] = None,
        increment_messages: bool = False
    ) -> None:
        """Create or update conversation metadata."""
        timestamp = datetime.now(timezone.utc).isoformat()

        with self._connect() as connection:
            # Check if exists
            existing = connection.execute(
                "SELECT conversation_id, message_count FROM conversation_metadata WHERE conversation_id = ?",
                (conversation_id,)
            ).fetchone()

            if existing:
                # Update existing
                new_count = existing["message_count"] + 2 if increment_messages else existing["message_count"]
                if title:
                    connection.execute(
                        "UPDATE conversation_metadata SET title = ?, updated_at = ?, message_count = ? WHERE conversation_id = ?",
                        (title, timestamp, new_count, conversation_id)
                    )
                else:
                    connection.execute(
                        "UPDATE conversation_metadata SET updated_at = ?, message_count = ? WHERE conversation_id = ?",
                        (timestamp, new_count, conversation_id)
                    )
            else:
                # Create new
                connection.execute(
                    "INSERT INTO conversation_metadata(conversation_id, title, created_at, updated_at, message_count) VALUES (?, ?, ?, ?, ?)",
                    (conversation_id, title, timestamp, timestamp, 2 if increment_messages else 0)
                )

    def save_response(
        self,
        conversation_id: str,
        turn_index: int,
        question: str,
        response_dict: dict
    ) -> None:
        """Save complete QueryResponse for restoration."""
        timestamp = datetime.now(timezone.utc).isoformat()
        response_json = json.dumps(response_dict)

        # Ensure metadata exists
        self.create_or_update_metadata(conversation_id)

        with self._connect() as connection:
            connection.execute(
                """INSERT OR REPLACE INTO conversation_responses(conversation_id, turn_index, question, response_json, created_at)
                   VALUES (?, ?, ?, ?, ?)""",
                (conversation_id, turn_index, question, response_json, timestamp)
            )

    def get_conversation_detail(self, conversation_id: str) -> Optional[dict]:
        """Get complete conversation with all responses."""
        with self._connect() as connection:
            # Get responses first (they might exist even if metadata doesn't)
            responses = connection.execute(
                "SELECT turn_index, question, response_json, created_at FROM conversation_responses WHERE conversation_id = ? ORDER BY turn_index ASC",
                (conversation_id,)
            ).fetchall()

            # If no responses, return None
            if not responses:
                return None

            # Get or create metadata
            metadata = connection.execute(
                "SELECT * FROM conversation_metadata WHERE conversation_id = ?",
                (conversation_id,)
            ).fetchone()

            if not metadata:
                # Create default metadata
                timestamp = datetime.now(timezone.utc).isoformat()
                connection.execute(
                    "INSERT INTO conversation_metadata(conversation_id, title, created_at, updated_at, message_count) VALUES (?, ?, ?, ?, ?)",
                    (conversation_id, None, timestamp, timestamp, len(responses) * 2)
                )
                metadata = connection.execute(
                    "SELECT * FROM conversation_metadata WHERE conversation_id = ?",
                    (conversation_id,)
                ).fetchone()

            return {
                "conversation_id": conversation_id,
                "title": metadata["title"],
                "created_at": metadata["created_at"],
                "updated_at": metadata["updated_at"],
                "message_count": metadata["message_count"],
                "turns": [
                    {
                        "turn_index": row["turn_index"],
                        "created_at": row["created_at"],
                        "question": row["question"],
                        "response": json.loads(row["response_json"])
                    }
                    for row in responses
                ]
            }

    def list_conversations(self, limit: int = 100, offset: int = 0) -> list[dict]:
        """List all conversations ordered by most recent."""
        with self._connect() as connection:
            rows = connection.execute(
                """SELECT conversation_id, title, created_at, updated_at, message_count
                   FROM conversation_metadata
                   ORDER BY updated_at DESC
                   LIMIT ? OFFSET ?""",
                (limit, offset)
            ).fetchall()

            conversations = []
            for row in rows:
                # Get first question for preview
                first_response = connection.execute(
                    "SELECT question FROM conversation_responses WHERE conversation_id = ? ORDER BY turn_index ASC LIMIT 1",
                    (row["conversation_id"],)
                ).fetchone()

                # Get referenced document count
                try:
                    from app.agents.conversation_memory import ConversationMemoryAgent
                    doc_ids = ConversationMemoryAgent(self.database_path).get_referenced_documents(row["conversation_id"])
                except:
                    doc_ids = []

                conversations.append({
                    "conversation_id": row["conversation_id"],
                    "title": row["title"] or (first_response["question"][:60] + "..." if first_response and len(first_response["question"]) > 60 else first_response["question"] if first_response else "New Conversation"),
                    "created_at": row["created_at"],
                    "updated_at": row["updated_at"],
                    "message_count": row["message_count"],
                    "document_count": len(doc_ids),
                    "first_query_preview": first_response["question"][:100] if first_response else None
                })

            return conversations

    def update_title(self, conversation_id: str, title: str) -> bool:
        """Update conversation title."""
        timestamp = datetime.now(timezone.utc).isoformat()

        with self._connect() as connection:
            cursor = connection.execute(
                "UPDATE conversation_metadata SET title = ?, updated_at = ? WHERE conversation_id = ?",
                (title, timestamp, conversation_id)
            )
            return cursor.rowcount > 0

    def delete_conversation(self, conversation_id: str) -> bool:
        """Delete conversation and all associated data."""
        from app.agents.conversation_memory import ConversationMemoryAgent
        from app.storage.clarification_state import ClarificationStateStore

        with self._connect() as connection:
            # Delete metadata
            connection.execute("DELETE FROM conversation_metadata WHERE conversation_id = ?", (conversation_id,))
            # Delete response history
            connection.execute("DELETE FROM conversation_responses WHERE conversation_id = ?", (conversation_id,))

        # Delete conversation messages
        try:
            ConversationMemoryAgent(self.database_path).clear(conversation_id)
        except:
            pass

        # Delete clarification state if exists
        try:
            ClarificationStateStore().resolve(conversation_id)
        except:
            pass

        logger.info(f"Deleted conversation {conversation_id}")
        return True

    def get_document_conversations(self, document_id: str) -> list[dict]:
        """Get conversations that reference a specific document."""
        # Query conversation_messages for document_ids in metadata
        with self._connect() as connection:
            # Try to query conversation_messages table
            try:
                rows = connection.execute(
                    """SELECT DISTINCT conversation_id
                       FROM conversation_messages
                       WHERE metadata LIKE ?""",
                    (f'%"{document_id}"%',)
                ).fetchall()
            except sqlite3.OperationalError:
                # Table doesn't exist in this database (test database)
                return []

            conversations = []
            for row in rows:
                metadata = connection.execute(
                    "SELECT title, updated_at FROM conversation_metadata WHERE conversation_id = ?",
                    (row["conversation_id"],)
                ).fetchone()

                # Get first question
                first_response = connection.execute(
                    "SELECT question FROM conversation_responses WHERE conversation_id = ? ORDER BY turn_index ASC LIMIT 1",
                    (row["conversation_id"],)
                ).fetchone()

                if metadata or first_response:
                    conversations.append({
                        "conversation_id": row["conversation_id"],
                        "title": metadata["title"] if metadata else (first_response["question"][:60] + "..." if first_response else "Untitled"),
                        "last_query": first_response["question"] if first_response else None,
                        "updated_at": metadata["updated_at"] if metadata else None
                    })

            # Sort by updated_at DESC
            conversations.sort(key=lambda x: x["updated_at"] or "", reverse=True)
            return conversations