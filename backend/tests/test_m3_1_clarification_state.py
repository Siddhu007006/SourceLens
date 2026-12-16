"""M3.1.1 Persistent Clarification State Tests.

Comprehensive test coverage for ClarificationStateStore:
  - Create, load, update operations
  - Add clarification response with turn tracking
  - State transitions (pending → resolved/cancelled/expired)
  - Restart persistence (survives process restart)
  - Session isolation (conversation boundaries)
  - Error handling (duplicate create, missing conversation)
  - Atomic operations (consistent state)
"""
import json
import sqlite3
import tempfile
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from app.storage.clarification_state import (
    ClarificationRequirement,
    ClarificationState,
    ClarificationStateStore,
    ClarificationStatus,
)


@pytest.fixture
def temp_db():
    """Create temporary database for each test."""
    with tempfile.NamedTemporaryFile(suffix=".sqlite3", delete=False) as f:
        db_path = Path(f.name)

    try:
        yield db_path
    finally:
        # Give SQLite a chance to release file handles
        import time
        time.sleep(0.1)
        # Cleanup
        try:
            if db_path.exists():
                db_path.unlink()
        except PermissionError:
            pass  # File still in use, skip cleanup


@pytest.fixture
def store(temp_db):
    """Create ClarificationStateStore with temporary database."""
    return ClarificationStateStore(database_path=temp_db)


@pytest.fixture
def sample_state():
    """Create sample clarification state."""
    return ClarificationState(
        conversation_id="test-conv-001",
        original_query="What were the sales last year?",
        refined_query="",
        document_ids=["doc1", "doc2"],
        requirements=[
            ClarificationRequirement(
                aspect="time_period",
                question="Which fiscal year?",
                resolved=False,
                response=None
            ),
            ClarificationRequirement(
                aspect="product_line",
                question="Which product line?",
                resolved=False,
                response=None
            )
        ],
        clarification_question="Which fiscal year and product line?",
        clarification_responses=[],
        turn_count=0,
        status=ClarificationStatus.PENDING,
    )


class TestClarificationStateStore:
    """Test suite for ClarificationStateStore."""

    def test_initialization_creates_schema(self, temp_db):
        """Test database initialization creates proper schema."""
        store = ClarificationStateStore(database_path=temp_db)

        # Check table exists
        with sqlite3.connect(temp_db) as conn:
            cursor = conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name='clarification_states'"
            )
            assert cursor.fetchone() is not None

            # Check indexes exist
            cursor = conn.execute(
                "SELECT name FROM sqlite_master WHERE type='index' AND name='idx_clarification_status'"
            )
            assert cursor.fetchone() is not None

    def test_create_state(self, store, sample_state):
        """Test creating a new clarification state."""
        store.create(sample_state)

        # Verify timestamps were set
        assert sample_state.created_at is not None
        assert sample_state.updated_at is not None

        # Verify stored in database
        loaded = store.load(sample_state.conversation_id)
        assert loaded is not None
        assert loaded.conversation_id == sample_state.conversation_id
        assert loaded.original_query == sample_state.original_query
        assert loaded.document_ids == sample_state.document_ids
        assert len(loaded.requirements) == 2
        assert loaded.requirements[0].aspect == "time_period"
        assert loaded.clarification_question == sample_state.clarification_question
        assert loaded.turn_count == 0
        assert loaded.status == ClarificationStatus.PENDING

    def test_create_duplicate_raises_error(self, store, sample_state):
        """Test creating duplicate conversation_id raises IntegrityError."""
        store.create(sample_state)

        duplicate_state = ClarificationState(
            conversation_id=sample_state.conversation_id,
            original_query="Different query",
        )

        with pytest.raises(sqlite3.IntegrityError):
            store.create(duplicate_state)

    def test_load_nonexistent_returns_none(self, store):
        """Test loading nonexistent conversation returns None."""
        result = store.load("nonexistent-conv-id")
        assert result is None

    def test_update_state(self, store, sample_state):
        """Test updating an existing clarification state."""
        store.create(sample_state)
        original_updated = sample_state.updated_at

        # Modify state
        sample_state.refined_query = "What were the sales for FY2023?"
        sample_state.requirements[0].resolved = True
        sample_state.requirements[0].response = "FY2023"

        store.update(sample_state)

        # Verify updates persisted
        loaded = store.load(sample_state.conversation_id)
        assert loaded.refined_query == "What were the sales for FY2023?"
        assert loaded.requirements[0].resolved is True
        assert loaded.requirements[0].response == "FY2023"
        assert loaded.updated_at > original_updated

    def test_update_nonexistent_raises_error(self, store):
        """Test updating nonexistent conversation raises ValueError."""
        state = ClarificationState(
            conversation_id="nonexistent-conv",
            original_query="Test query",
        )

        with pytest.raises(ValueError, match="No clarification state found"):
            store.update(state)

    def test_add_clarification_response(self, store, sample_state):
        """Test adding clarification response increments turn count."""
        store.create(sample_state)

        # Add first response
        store.add_clarification_response(
            conversation_id=sample_state.conversation_id,
            response="FY2023",
            refined_query="What were the sales for FY2023?"
        )

        loaded = store.load(sample_state.conversation_id)
        assert len(loaded.clarification_responses) == 1
        assert loaded.clarification_responses[0] == "FY2023"
        assert loaded.refined_query == "What were the sales for FY2023?"
        assert loaded.turn_count == 1
        assert loaded.status == ClarificationStatus.PENDING

        # Add second response
        store.add_clarification_response(
            conversation_id=sample_state.conversation_id,
            response="Product Line A",
            refined_query="What were the sales for FY2023 Product Line A?"
        )

        loaded = store.load(sample_state.conversation_id)
        assert len(loaded.clarification_responses) == 2
        assert loaded.clarification_responses[1] == "Product Line A"
        assert loaded.refined_query == "What were the sales for FY2023 Product Line A?"
        assert loaded.turn_count == 2

    def test_add_response_to_nonexistent_raises_error(self, store):
        """Test adding response to nonexistent conversation raises ValueError."""
        with pytest.raises(ValueError, match="No clarification state found"):
            store.add_clarification_response(
                conversation_id="nonexistent-conv",
                response="Test response",
                refined_query="Test query"
            )

    def test_add_response_to_resolved_raises_error(self, store, sample_state):
        """Test adding response to resolved clarification raises ValueError."""
        store.create(sample_state)
        store.resolve(sample_state.conversation_id)

        with pytest.raises(ValueError, match="Cannot add response to resolved clarification"):
            store.add_clarification_response(
                conversation_id=sample_state.conversation_id,
                response="Test response",
                refined_query="Test query"
            )

    def test_resolve_state(self, store, sample_state):
        """Test resolving a pending clarification."""
        store.create(sample_state)
        store.resolve(sample_state.conversation_id)

        loaded = store.load(sample_state.conversation_id)
        assert loaded.status == ClarificationStatus.RESOLVED

    def test_resolve_nonexistent_raises_error(self, store):
        """Test resolving nonexistent conversation raises ValueError."""
        with pytest.raises(ValueError, match="No clarification state found"):
            store.resolve("nonexistent-conv")

    def test_cancel_state(self, store, sample_state):
        """Test cancelling a pending clarification."""
        store.create(sample_state)
        store.cancel(sample_state.conversation_id)

        loaded = store.load(sample_state.conversation_id)
        assert loaded.status == ClarificationStatus.CANCELLED

    def test_cancel_nonexistent_raises_error(self, store):
        """Test cancelling nonexistent conversation raises ValueError."""
        with pytest.raises(ValueError, match="No clarification state found"):
            store.cancel("nonexistent-conv")

    def test_expire_stale_states(self, store, temp_db):
        """Test expiring old pending clarifications."""
        # Create old state (25 hours ago)
        old_state = ClarificationState(
            conversation_id="old-conv",
            original_query="Old query",
            status=ClarificationStatus.PENDING,
        )
        store.create(old_state)

        # Manually backdate created_at
        old_timestamp = (datetime.now(timezone.utc) - timedelta(hours=25)).isoformat()
        with sqlite3.connect(temp_db) as conn:
            conn.execute(
                "UPDATE clarification_states SET created_at = ? WHERE conversation_id = ?",
                (old_timestamp, "old-conv")
            )

        # Create recent state (1 hour ago)
        recent_state = ClarificationState(
            conversation_id="recent-conv",
            original_query="Recent query",
            status=ClarificationStatus.PENDING,
        )
        store.create(recent_state)

        # Create already-resolved state (should not be expired)
        resolved_state = ClarificationState(
            conversation_id="resolved-conv",
            original_query="Resolved query",
            status=ClarificationStatus.RESOLVED,
        )
        store.create(resolved_state)

        # Backdate resolved state
        with sqlite3.connect(temp_db) as conn:
            conn.execute(
                "UPDATE clarification_states SET created_at = ? WHERE conversation_id = ?",
                (old_timestamp, "resolved-conv")
            )

        # Expire stale states (> 24 hours)
        expired_count = store.expire_stale(max_age_hours=24)

        assert expired_count == 1

        old_loaded = store.load("old-conv")
        assert old_loaded.status == ClarificationStatus.EXPIRED

        recent_loaded = store.load("recent-conv")
        assert recent_loaded.status == ClarificationStatus.PENDING

        resolved_loaded = store.load("resolved-conv")
        assert resolved_loaded.status == ClarificationStatus.RESOLVED

    def test_clear_state(self, store, sample_state):
        """Test clearing a clarification state."""
        store.create(sample_state)
        assert store.load(sample_state.conversation_id) is not None

        store.clear(sample_state.conversation_id)
        assert store.load(sample_state.conversation_id) is None

    def test_get_pending_count(self, store):
        """Test counting pending clarifications."""
        assert store.get_pending_count() == 0

        # Create pending states
        for i in range(3):
            state = ClarificationState(
                conversation_id=f"conv-{i}",
                original_query=f"Query {i}",
                status=ClarificationStatus.PENDING,
            )
            store.create(state)

        assert store.get_pending_count() == 3

        # Resolve one
        store.resolve("conv-0")
        assert store.get_pending_count() == 2

    def test_restart_persistence(self, temp_db, sample_state):
        """Test state survives store recreation (restart simulation)."""
        # Create state with first store instance
        store1 = ClarificationStateStore(database_path=temp_db)
        store1.create(sample_state)

        # Create new store instance (simulates restart)
        store2 = ClarificationStateStore(database_path=temp_db)
        loaded = store2.load(sample_state.conversation_id)

        assert loaded is not None
        assert loaded.conversation_id == sample_state.conversation_id
        assert loaded.original_query == sample_state.original_query
        assert loaded.turn_count == 0
        assert loaded.status == ClarificationStatus.PENDING

    def test_session_isolation(self, store):
        """Test conversation states are strictly isolated."""
        state1 = ClarificationState(
            conversation_id="conv-1",
            original_query="Query 1",
            document_ids=["doc1"],
        )
        state2 = ClarificationState(
            conversation_id="conv-2",
            original_query="Query 2",
            document_ids=["doc2"],
        )

        store.create(state1)
        store.create(state2)

        # Load conv-1 should not see conv-2 data
        loaded1 = store.load("conv-1")
        assert loaded1.conversation_id == "conv-1"
        assert loaded1.original_query == "Query 1"
        assert loaded1.document_ids == ["doc1"]

        # Load conv-2 should not see conv-1 data
        loaded2 = store.load("conv-2")
        assert loaded2.conversation_id == "conv-2"
        assert loaded2.original_query == "Query 2"
        assert loaded2.document_ids == ["doc2"]

        # Clear conv-1 should not affect conv-2
        store.clear("conv-1")
        assert store.load("conv-1") is None
        assert store.load("conv-2") is not None

    def test_requirements_serialization(self, store):
        """Test ClarificationRequirement serialization round-trip."""
        state = ClarificationState(
            conversation_id="test-conv",
            original_query="Test query",
            requirements=[
                ClarificationRequirement(
                    aspect="aspect1",
                    question="Question 1?",
                    resolved=False,
                    response=None
                ),
                ClarificationRequirement(
                    aspect="aspect2",
                    question="Question 2?",
                    resolved=True,
                    response="Answer 2"
                ),
            ],
        )

        store.create(state)
        loaded = store.load("test-conv")

        assert len(loaded.requirements) == 2

        req1 = loaded.requirements[0]
        assert req1.aspect == "aspect1"
        assert req1.question == "Question 1?"
        assert req1.resolved is False
        assert req1.response is None

        req2 = loaded.requirements[1]
        assert req2.aspect == "aspect2"
        assert req2.question == "Question 2?"
        assert req2.resolved is True
        assert req2.response == "Answer 2"

    def test_empty_lists_serialization(self, store):
        """Test empty document_ids and responses serialize correctly."""
        state = ClarificationState(
            conversation_id="test-conv",
            original_query="Test query",
            document_ids=[],
            requirements=[],
            clarification_responses=[],
        )

        store.create(state)
        loaded = store.load("test-conv")

        assert loaded.document_ids == []
        assert loaded.requirements == []
        assert loaded.clarification_responses == []

    def test_atomic_operations(self, store, sample_state):
        """Test operations are atomic (no partial updates)."""
        store.create(sample_state)

        # Attempt to add response to nonexistent conversation (should fail)
        try:
            store.add_clarification_response(
                conversation_id="nonexistent-conv",
                response="Test",
                refined_query="Test"
            )
        except ValueError:
            pass

        # Original state should be unchanged
        loaded = store.load(sample_state.conversation_id)
        assert len(loaded.clarification_responses) == 0
        assert loaded.turn_count == 0
        assert loaded.refined_query == ""


@pytest.mark.parametrize("terminal", [ClarificationStatus.RESOLVED, ClarificationStatus.CANCELLED, ClarificationStatus.EXPIRED])
def test_start_episode_after_terminal(store, sample_state, terminal):
    store.create(sample_state)
    sample_state.status = terminal
    store.update(sample_state)
    replacement = ClarificationState(conversation_id=sample_state.conversation_id, original_query="New question")
    store.start_episode(replacement)
    loaded = store.load(sample_state.conversation_id)
    assert loaded.status == ClarificationStatus.PENDING
    assert loaded.original_query == "New question"
    assert loaded.clarification_responses == []
    assert loaded.turn_count == 0


def test_start_episode_does_not_overwrite_pending(store, sample_state):
    store.create(sample_state)
    with pytest.raises(ValueError):
        store.start_episode(ClarificationState(conversation_id=sample_state.conversation_id, original_query="Other question"))
    loaded = store.load(sample_state.conversation_id)
    assert loaded.original_query == sample_state.original_query
    assert loaded.status == ClarificationStatus.PENDING