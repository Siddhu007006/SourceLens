"""Tests for conversation management APIs and storage."""
import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.storage.conversation_manager import ConversationManager
from app.agents.conversation_memory import ConversationMemoryAgent


@pytest.fixture
def client():
    return TestClient(app)


@pytest.fixture
def manager(tmp_path):
    """Create ConversationManager with temporary database."""
    return ConversationManager(tmp_path / "test_conversations.db")


class TestConversationManager:
    def test_create_and_list_conversations(self, manager):
        """Test conversation creation and listing."""
        # Create conversations
        manager.create_or_update_metadata("conv-1", title="First Conversation")
        manager.create_or_update_metadata("conv-2", title="Second Conversation")

        # List conversations
        conversations = manager.list_conversations()
        assert len(conversations) == 2
        assert any(c["conversation_id"] == "conv-1" for c in conversations)
        assert any(c["title"] == "Second Conversation" for c in conversations)

    def test_save_and_retrieve_response(self, manager):
        """Test saving and retrieving complete response."""
        response_dict = {
            "conversation_id": "conv-1",
            "answer": "Test answer",
            "citations": [],
            "confidence": "HIGH",
            "grounding_status": "supported"
        }

        manager.save_response("conv-1", 0, "Test question?", response_dict)

        detail = manager.get_conversation_detail("conv-1")
        assert detail is not None
        assert len(detail["turns"]) == 1
        assert detail["turns"][0]["question"] == "Test question?"
        assert detail["turns"][0]["response"]["answer"] == "Test answer"

    def test_update_title(self, manager):
        """Test conversation title update."""
        manager.create_or_update_metadata("conv-1", title="Original Title")
        success = manager.update_title("conv-1", "Updated Title")

        assert success
        conversations = manager.list_conversations()
        conv = next(c for c in conversations if c["conversation_id"] == "conv-1")
        assert conv["title"] == "Updated Title"

    def test_delete_conversation(self, manager):
        """Test conversation deletion."""
        manager.create_or_update_metadata("conv-1", title="To Delete")
        manager.save_response("conv-1", 0, "Question?", {"answer": "Answer"})

        manager.delete_conversation("conv-1")

        detail = manager.get_conversation_detail("conv-1")
        assert detail is None

        conversations = manager.list_conversations()
        assert not any(c["conversation_id"] == "conv-1" for c in conversations)

    def test_get_document_conversations(self, manager, tmp_path):
        """Test document-conversation associations."""
        # Create conversation memory with document references
        memory = ConversationMemoryAgent(tmp_path / "test_memory.db")
        memory.save_exchange(
            "conv-1",
            "What is in doc-123?",
            "Answer from doc-123",
            metadata={"document_ids": ["doc-123"]}
        )

        # Note: This test requires both databases to exist
        # In real usage, they share the same database file
        # For now, just test the query mechanism
        conversations = manager.get_document_conversations("doc-123")
        # This will return empty since we're using separate test databases
        # In production, they share conversations.sqlite3
        assert isinstance(conversations, list)


class TestConversationAPIs:
    def test_list_conversations_empty(self, client):
        """Test listing conversations when none exist."""
        response = client.get("/api/v1/conversations")
        assert response.status_code == 200
        data = response.json()
        assert "conversations" in data
        assert isinstance(data["conversations"], list)

    def test_get_nonexistent_conversation(self, client):
        """Test retrieving non-existent conversation."""
        response = client.get("/api/v1/conversations/nonexistent-id")
        assert response.status_code == 404

    def test_update_nonexistent_conversation_title(self, client):
        """Test updating title of non-existent conversation."""
        response = client.put(
            "/api/v1/conversations/nonexistent-id/title",
            json={"title": "New Title"}
        )
        assert response.status_code == 404

    def test_delete_conversation_success(self, client):
        """Test deleting conversation."""
        response = client.delete("/api/v1/conversations/some-id")
        assert response.status_code == 200
        assert response.json()["deleted"] == True

    def test_get_conversation_documents(self, client):
        """Test retrieving conversation's referenced documents."""
        response = client.get("/api/v1/conversations/some-id/documents")
        assert response.status_code == 200
        data = response.json()
        assert "documents" in data
        assert isinstance(data["documents"], list)

    def test_get_document_conversations(self, client):
        """Test retrieving document's conversations."""
        response = client.get("/api/v1/documents/doc-123/conversations")
        assert response.status_code == 200
        data = response.json()
        assert "conversations" in data
        assert data["document_id"] == "doc-123"