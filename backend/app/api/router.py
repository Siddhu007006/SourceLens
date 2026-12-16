"""API router aggregation."""

from fastapi import APIRouter

from app.api.routes import analytics, conversations, documents, query

api_router = APIRouter(prefix="/api/v1")
api_router.include_router(documents.router, tags=["documents"])
api_router.include_router(query.router, tags=["query"])
api_router.include_router(conversations.router, tags=["conversations"])
api_router.include_router(analytics.router, tags=["analytics"])