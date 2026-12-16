"""Pydantic response models for every API endpoint."""

from typing import List, Optional

from pydantic import BaseModel, Field


class DocumentMetadataResponse(BaseModel):
    document_id: str
    filename: str
    file_type: str
    chunk_count: int
    size_bytes: int
    created_at: str


class DocumentListResponse(BaseModel):
    documents: List[DocumentMetadataResponse]
    total: int


class DocumentDeleteResponse(BaseModel):
    document_id: str
    deleted: bool = True


class DocumentUploadResponse(BaseModel):
    document_id: str
    filename: str
    file_type: str
    chunk_count: int
    size_bytes: int


class Citation(BaseModel):
    document_id: str
    filename: str
    page_number: Optional[int] = None
    section: Optional[str] = None
    chunk_id: str
    excerpt: str = Field(..., description="A short excerpt from the source chunk.")


class RetrievalMetadata(BaseModel):
    candidate_count: int = 0
    reranked_count: int = 0
    selected_count: int = 0
    rewrite_applied: bool = False
    rewritten_query: Optional[str] = None
    rewrite_reason: Optional[str] = None
    retry_count: int = 0


class ChunkTransparency(BaseModel):
    """M3.4 Response Transparency - Detailed chunk information."""
    chunk_id: str
    document_id: str
    document_name: str
    page_number: Optional[int] = None
    section: Optional[str] = None
    text: str = Field(..., description="Full chunk text")
    retrieval_score: float = Field(..., description="Initial vector similarity score (cosine, 0-1)")
    rerank_score: Optional[float] = Field(None, description="Reranking score if reranked")
    was_cited: bool = Field(..., description="Whether this chunk was cited in the answer")
    citation_markers: list[str] = Field(default_factory=list, description="Citation markers like ['S1', 'S3']")


class TransparencyPanel(BaseModel):
    """M3.4 Complete response transparency information."""
    retrieved_chunks: list[ChunkTransparency] = Field(
        default_factory=list,
        description="All chunks from initial retrieval"
    )
    reranked_chunks: list[ChunkTransparency] = Field(
        default_factory=list,
        description="Chunks after reranking (top-k)"
    )
    selected_chunks: list[ChunkTransparency] = Field(
        default_factory=list,
        description="Chunks supplied to response generation"
    )
    cited_chunks: list[ChunkTransparency] = Field(
        default_factory=list,
        description="Chunks actually cited in answer"
    )
    stage_timing: dict = Field(
        default_factory=dict,
        description="Per-stage timing in milliseconds"
    )


class QueryResponse(BaseModel):
    conversation_id: Optional[str] = None
    clarification_required: bool = False
    answer: str
    citations: List[Citation]
    confidence: str = Field(
        default="MODERATE",
        description="Answer confidence level (HIGH | MODERATE | LOW). "
                    "This is a heuristic estimate based on evidence quality and grounding, "
                    "not a guarantee of accuracy."
    )
    answer_confidence_score: Optional[float] = Field(
        None,
        description="Numeric evidence-support score between 0.0 and 1.0. "
                       "Derived from FAISS similarity, chunk quality, grounding status, and query type. "
                       "Represents evidence strength, NOT a probability of correctness.",
        ge=0.0,
        le=1.0,
    )
    grounding_status: str = Field(
        ..., description="supported | partially_supported | unsupported | insufficient_context | clarification_required"
    )
    query_type: Optional[str] = Field(
        None,
        description='Query category: factual, procedural, comparative, or ambiguous'
    )
    query_classification_confidence: Optional[float] = Field(
        None,
        description='Classification confidence between 0.0 and 1.0',
        ge=0.0,
        le=1.0,
    )
    retrieval_metadata: RetrievalMetadata
    transparency: Optional[TransparencyPanel] = Field(
        None,
        description="M3.4 Detailed transparency information (optional, controlled by API parameter)"
    )


class ErrorResponse(BaseModel):
    error: dict

    class Config:
        arbitrary_types_allowed = True