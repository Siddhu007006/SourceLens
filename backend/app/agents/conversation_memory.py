"""M3.2 Conversation Memory Agent - Maintains context across multi-turn interactions.

This agent provides persistent conversation history storage and retrieval,
enabling follow-up questions, pronoun resolution, and topic continuation.

Features:
  - SQLite-backed persistent storage
  - Bounded context windows (configurable limit)
  - Conversation ID isolation (strict session boundaries)
  - Referenced document tracking
  - Entity and topic extraction
  - Restart-safe persistence
  - Safe handling of deleted documents

Design:
  - Conversation history is NOT knowledge base evidence
  - Previous answers are NOT treated as verified facts
  - History provides conversational context only
  - Retrieval always uses the actual knowledge base
"""
import json
import logging
import re
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from app.core.config import settings

logger = logging.getLogger("app.agents.conversation_memory")


class ConversationMemoryAgent:
    """Loads recent turns and persists user/assistant messages per conversation."""

    def __init__(self, database_path: str | Path | None = None) -> None:
        self.database_path = Path(database_path or settings.conversation_db_path)
        self.database_path.parent.mkdir(parents=True, exist_ok=True)
        self._initialize()

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.database_path, timeout=10)
        connection.row_factory = sqlite3.Row
        return connection

    def _initialize(self) -> None:
        """Initialize conversation storage schema with metadata tracking."""
        with self._connect() as connection:
            connection.execute(
                """CREATE TABLE IF NOT EXISTS conversation_messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    conversation_id TEXT NOT NULL,
                    role TEXT NOT NULL CHECK(role IN ('user', 'assistant')),
                    content TEXT NOT NULL,
                    metadata TEXT,
                    created_at TEXT NOT NULL
                )"""
            )
            connection.execute(
                "CREATE INDEX IF NOT EXISTS idx_conversation_messages_session ON conversation_messages(conversation_id, id)"
            )

            # Add metadata column if upgrading from old schema
            try:
                connection.execute("SELECT metadata FROM conversation_messages LIMIT 1")
            except sqlite3.OperationalError:
                logger.info("Adding metadata column to conversation_messages table")
                connection.execute("ALTER TABLE conversation_messages ADD COLUMN metadata TEXT")

    def load(self, conversation_id: str, include_metadata: bool = False) -> list[dict]:
        """Load recent conversation history (backward compatibility).

        Simple last-N message loading. Use load_relevant() for semantic selection.

        Args:
            conversation_id: Session identifier
            include_metadata: Include metadata (document_ids, entities, etc.)

        Returns:
            List of message dicts with role and content (and optional metadata)
        """
        limit = max(2, settings.conversation_history_limit)
        with self._connect() as connection:
            if include_metadata:
                rows = connection.execute(
                    "SELECT role, content, metadata FROM conversation_messages WHERE conversation_id = ? ORDER BY id DESC LIMIT ?",
                    (conversation_id, limit),
                ).fetchall()
            else:
                rows = connection.execute(
                    "SELECT role, content FROM conversation_messages WHERE conversation_id = ? ORDER BY id DESC LIMIT ?",
                    (conversation_id, limit),
                ).fetchall()

        messages = []
        for row in reversed(rows):
            msg = {"role": row["role"], "content": row["content"]}
            if include_metadata and "metadata" in row.keys() and row["metadata"]:
                try:
                    msg["metadata"] = json.loads(row["metadata"])
                except (json.JSONDecodeError, TypeError):
                    pass
            messages.append(msg)

        logger.debug(f"Loaded {len(messages)} messages for conversation {conversation_id}")
        return messages

    def load_relevant(
        self,
        conversation_id: str,
        current_query: str,
        max_tokens: int = 2000,
        include_metadata: bool = False
    ) -> list[dict]:
        """Load relevant conversation context using semantic relevance and token budgeting.

        Selection criteria:
        - Semantic relevance to current query (entity overlap, keyword matching)
        - Topic continuity (similar entities/topics)
        - Referenced documents (document ID overlap)
        - Recency (more recent messages preferred)
        - Explicit references (pronouns like "it", "that", "previous")
        - Pending clarification context

        Args:
            conversation_id: Session identifier
            current_query: Current user query for relevance scoring
            max_tokens: Maximum token budget for history (approximate)
            include_metadata: Include metadata in returned messages

        Returns:
            List of relevant message dicts, ordered chronologically
        """
        # Load all messages with metadata for scoring
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT id, role, content, metadata, created_at FROM conversation_messages WHERE conversation_id = ? ORDER BY id ASC",
                (conversation_id,),
            ).fetchall()

        if not rows:
            return []

        # Extract query features for relevance scoring
        query_lower = current_query.lower()
        query_entities = self._extract_entities_from_text(current_query)
        has_pronoun_reference = any(word in query_lower for word in ['it', 'that', 'this', 'them', 'those', 'previous', 'earlier', 'above'])

        # Score each message pair (user+assistant exchange)
        scored_exchanges = []
        for i in range(0, len(rows), 2):
            if i + 1 >= len(rows):
                break

            user_row = rows[i]
            assistant_row = rows[i + 1]

            # Parse metadata
            user_meta = {}
            assistant_meta = {}
            if user_row["metadata"]:
                try:
                    user_meta = json.loads(user_row["metadata"])
                except:
                    pass
            if assistant_row["metadata"]:
                try:
                    assistant_meta = json.loads(assistant_row["metadata"])
                except:
                    pass

            # Calculate relevance score
            score = 0.0

            # 1. Recency (most recent gets highest score)
            recency_score = i / max(1, len(rows) - 1)  # 0.0 (oldest) to 1.0 (most recent)
            score += recency_score * 10  # Weight: 10

            # 2. Entity/topic overlap
            message_entities = set((user_meta.get("entities") or []) + (assistant_meta.get("entities") or []))
            if message_entities and query_entities:
                overlap = len(message_entities & query_entities)
                score += (overlap / len(query_entities)) * 20  # Weight: 20

            # 3. Keyword matching in content
            user_content_lower = user_row["content"].lower()
            assistant_content_lower = assistant_row["content"].lower()
            keyword_matches = sum(1 for entity in query_entities
                                 if entity in user_content_lower or entity in assistant_content_lower)
            if query_entities:
                score += (keyword_matches / len(query_entities)) * 15  # Weight: 15

            # 4. Document ID overlap
            query_doc_ids = set()  # Will be passed separately in context
            message_doc_ids = set(assistant_meta.get("document_ids") or [])
            if query_doc_ids and message_doc_ids:
                doc_overlap = len(query_doc_ids & message_doc_ids)
                score += doc_overlap * 5  # Weight: 5 per doc

            # 5. Explicit reference bonus (if query has pronouns, boost recent messages)
            if has_pronoun_reference:
                # Last 2 exchanges get significant boost
                if i >= len(rows) - 4:
                    score += 30  # Strong boost for most recent when pronouns present

            # 6. Clarification context (always include if present)
            if assistant_meta.get("clarification_question"):
                score += 50  # Very high priority for clarification context

            scored_exchanges.append({
                "score": score,
                "user_id": user_row["id"],
                "assistant_id": assistant_row["id"],
                "user_msg": {
                    "role": "user",
                    "content": user_row["content"],
                    "metadata": user_meta if include_metadata else None
                },
                "assistant_msg": {
                    "role": "assistant",
                    "content": assistant_row["content"],
                    "metadata": assistant_meta if include_metadata else None
                },
                "estimated_tokens": self._estimate_tokens(user_row["content"] + assistant_row["content"])
            })

        # Sort by score (descending)
        scored_exchanges.sort(key=lambda x: x["score"], reverse=True)

        # Select exchanges within token budget
        selected_exchanges = []
        total_tokens = 0

        for exchange in scored_exchanges:
            if total_tokens + exchange["estimated_tokens"] <= max_tokens:
                selected_exchanges.append(exchange)
                total_tokens += exchange["estimated_tokens"]

        # Sort selected exchanges chronologically
        selected_exchanges.sort(key=lambda x: x["user_id"])

        # Build message list
        messages = []
        for exchange in selected_exchanges:
            messages.append(exchange["user_msg"])
            messages.append(exchange["assistant_msg"])

        logger.debug(f"Selected {len(messages)//2} relevant exchanges ({total_tokens} tokens) from {len(scored_exchanges)} total")
        return messages

    def _estimate_tokens(self, text: str) -> int:
        """Estimate token count for text (rough approximation).

        Uses simple heuristic: ~4 characters per token for English text.
        """
        return max(1, len(text) // 4)

    def _extract_entities_from_text(self, text: str) -> set[str]:
        """Extract key entities from text (improved word-based extraction).

        Args:
            text: Text to extract entities from

        Returns:
            Set of significant words (4+ chars, excluding common stopwords)
            Prioritizes capitalized terms (likely proper nouns) and content words
        """
        # Extended stopwords including pronouns and common verbs
        stopwords = {
            'that', 'this', 'with', 'from', 'have', 'been', 'were', 'what',
            'when', 'where', 'which', 'their', 'there', 'would', 'could', 'should',
            'it', 'they', 'them', 'its', 'those', 'these', 'does', 'did', 'will',
            'about', 'into', 'through', 'during', 'before', 'after', 'above', 'below',
            'some', 'such', 'your', 'more', 'most', 'other', 'only', 'very', 'just'
        }

        # Extract capitalized terms (likely proper nouns/topics)
        capitalized = re.findall(r'\b[A-Z][a-z]{3,}\b', text)

        # Extract longer content words (5+ chars)
        content_words = re.findall(r'\b\w{5,}\b', text)

        # Combine and filter
        entities = set()
        for word in capitalized + content_words:
            w_lower = word.lower()
            if w_lower not in stopwords:
                entities.add(w_lower)

        # Limit to most significant entities (top 15 by frequency in future)
        if len(entities) > 15:
            # Prioritize capitalized terms
            capitalized_set = {w.lower() for w in capitalized if w.lower() not in stopwords}
            remaining = entities - capitalized_set
            entities = capitalized_set.union(set(list(remaining)[:15 - len(capitalized_set)]))

        return entities

    def save_exchange(
        self,
        conversation_id: str,
        user_message: str,
        assistant_message: str,
        metadata: Optional[dict] = None
    ) -> None:
        """Save a user-assistant exchange with optional metadata.

        Args:
            conversation_id: Session identifier
            user_message: User's question (original or refined query)
            assistant_message: Assistant's answer or clarification question
            metadata: Optional metadata with keys:
                - document_ids: Referenced documents
                - grounding_status: Answer grounding quality
                - confidence: Answer confidence level
                - query_type: Query classification
                - refined_query: Refined query if clarification was used
                - clarification_question: Clarification question if asked
                - clarification_response: User's clarification response
                - entities: Extracted entities/topics
        """
        timestamp = datetime.now(timezone.utc).isoformat()

        # Enhance metadata with entities extraction
        if metadata is None:
            metadata = {}

        # Extract entities from messages if not provided
        if "entities" not in metadata:
            entities = self._extract_entities_from_text(user_message + " " + assistant_message)
            if entities:
                metadata["entities"] = list(entities)[:20]  # Limit to top 20

        # Store both user and assistant messages with appropriate metadata
        user_metadata = {
            "original_query": user_message,
            "refined_query": metadata.get("refined_query"),
            "entities": metadata.get("entities", []),
        }

        assistant_metadata = {
            "document_ids": metadata.get("document_ids", []),
            "grounding_status": metadata.get("grounding_status"),
            "confidence": metadata.get("confidence"),
            "query_type": metadata.get("query_type"),
            "clarification_question": metadata.get("clarification_question"),
            "entities": metadata.get("entities", []),
        }

        user_metadata_json = json.dumps(user_metadata)
        assistant_metadata_json = json.dumps(assistant_metadata)

        with self._connect() as connection:
            connection.executemany(
                "INSERT INTO conversation_messages(conversation_id, role, content, metadata, created_at) VALUES (?, ?, ?, ?, ?)",
                [
                    (conversation_id, "user", user_message, user_metadata_json, timestamp),
                    (conversation_id, "assistant", assistant_message, assistant_metadata_json, timestamp),
                ],
            )
            limit = max(2, settings.conversation_history_limit)
            connection.execute(
                """DELETE FROM conversation_messages
                   WHERE conversation_id = ? AND id NOT IN (
                     SELECT id FROM conversation_messages WHERE conversation_id = ? ORDER BY id DESC LIMIT ?
                   )""",
                (conversation_id, conversation_id, limit),
            )

        logger.debug(f"Saved exchange to conversation {conversation_id}")

    def get_referenced_documents(self, conversation_id: str) -> list[str]:
        """Extract document IDs referenced in recent conversation.

        Returns:
            List of document IDs mentioned in conversation history
        """
        messages = self.load(conversation_id, include_metadata=True)
        document_ids = set()

        for msg in messages:
            if "metadata" in msg and msg["metadata"] and "document_ids" in msg["metadata"]:
                document_ids.update(msg["metadata"]["document_ids"])

        return list(document_ids)

    def extract_entities(self, conversation_id: str) -> set[str]:
        """Extract key entities and topics from conversation.

        Returns:
            Set of significant words/entities (4+ chars)
        """
        messages = self.load(conversation_id)
        entities = set()

        for msg in messages:
            # Extract words 4+ characters (filtering out common words)
            words = re.findall(r'\b[A-Z][a-z]{3,}\b|\b\w{4,}\b', msg["content"])
            entities.update(w.lower() for w in words)

        return entities

    def clear(self, conversation_id: str) -> None:
        """Delete all messages for a conversation."""
        with self._connect() as connection:
            connection.execute("DELETE FROM conversation_messages WHERE conversation_id = ?", (conversation_id,))
        logger.info(f"Cleared conversation {conversation_id}")

    def get_last_user_query(self, conversation_id: str) -> Optional[str]:
        """Get the most recent user query.

        Returns:
            Last user message content or None
        """
        with self._connect() as connection:
            row = connection.execute(
                "SELECT content FROM conversation_messages WHERE conversation_id = ? AND role = 'user' ORDER BY id DESC LIMIT 1",
                (conversation_id,),
            ).fetchone()

        return row["content"] if row else None