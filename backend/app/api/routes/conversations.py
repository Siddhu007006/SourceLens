"""Conversation history API routes."""
import logging
from typing import Optional

from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel, Field

from app.storage.conversation_manager import ConversationManager

logger = logging.getLogger("app.api.routes.conversations")
router = APIRouter()  # No prefix here - it's added by api_router


class UpdateTitleRequest(BaseModel):
    title: str = Field(..., min_length=1, max_length=200)


@router.get("/conversations")
async def list_conversations(
    limit: int = Query(100, ge=1, le=500),
    offset: int = Query(0, ge=0)
):
    """List all conversations ordered by most recent activity."""
    manager = ConversationManager()
    conversations = manager.list_conversations(limit=limit, offset=offset)
    return {
        "conversations": conversations,
        "total": len(conversations),
        "limit": limit,
        "offset": offset
    }


@router.get("/conversations/{conversation_id}")
async def get_conversation_detail(conversation_id: str):
    """Get complete conversation history with all turns."""
    manager = ConversationManager()
    detail = manager.get_conversation_detail(conversation_id)

    if not detail:
        raise HTTPException(status_code=404, detail="Conversation not found")

    return detail


@router.put("/conversations/{conversation_id}/title")
async def update_conversation_title(conversation_id: str, request: UpdateTitleRequest):
    """Update conversation title."""
    manager = ConversationManager()
    success = manager.update_title(conversation_id, request.title)

    if not success:
        raise HTTPException(status_code=404, detail="Conversation not found")

    return {"conversation_id": conversation_id, "title": request.title}


@router.delete("/conversations/{conversation_id}")
async def delete_conversation(conversation_id: str):
    """Delete conversation and all associated data."""
    manager = ConversationManager()
    manager.delete_conversation(conversation_id)
    return {"deleted": True}


@router.get("/conversations/{conversation_id}/documents")
async def get_conversation_documents(conversation_id: str):
    """Get documents referenced in this conversation."""
    from app.agents.conversation_memory import ConversationMemoryAgent

    agent = ConversationMemoryAgent()
    document_ids = agent.get_referenced_documents(conversation_id)

    # Get document metadata
    from app.storage.documents import DocumentStore
    doc_store = DocumentStore()
    documents = []

    for doc_id in document_ids:
        try:
            doc = doc_store.get_document_metadata(doc_id)
            if doc:
                documents.append({
                    "document_id": doc.document_id,
                    "filename": doc.filename,
                    "file_type": doc.file_type,
                    "chunk_count": doc.chunk_count
                })
        except:
            # Document might have been deleted
            documents.append({
                "document_id": doc_id,
                "filename": f"[Deleted] {doc_id[:8]}",
                "file_type": "unknown",
                "chunk_count": 0
            })

    return {"documents": documents}