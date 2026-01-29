"""Pydantic schemas for API request/response validation."""

from datetime import datetime
from typing import Optional

from pydantic import BaseModel, Field


# ============ Document Schemas ============


class DocumentMetadata(BaseModel):
    """Metadata for an uploaded document."""

    id: str
    filename: str
    upload_time: datetime
    num_chunks: int
    file_size_bytes: int


class DocumentUploadResponse(BaseModel):
    """Response after successful document upload."""

    success: bool = True
    message: str
    document: DocumentMetadata


class DocumentListResponse(BaseModel):
    """Response containing list of all documents."""

    documents: list[DocumentMetadata]
    total_count: int


class DocumentDeleteResponse(BaseModel):
    """Response after document deletion."""

    success: bool = True
    message: str
    document_id: str


# ============ Query Schemas ============


class QueryRequest(BaseModel):
    """Request to query the RAG system."""

    query: str = Field(..., min_length=1, max_length=2000)
    top_k: Optional[int] = Field(default=None, ge=1, le=20)


class SourceChunk(BaseModel):
    """A source chunk used to generate the answer."""

    document_id: str
    document_name: str
    content: str
    relevance_score: float
    page_number: Optional[int] = None


class QueryResponse(BaseModel):
    """Response from the RAG query."""

    answer: str
    sources: list[SourceChunk]
    has_sufficient_context: bool
    query: str


# ============ Health Schemas ============


class HealthResponse(BaseModel):
    """Health check response."""

    status: str = "healthy"
    version: str
    documents_indexed: int
    vector_store_ready: bool


# ============ Error Schemas ============


class ErrorResponse(BaseModel):
    """Standard error response."""

    error: str
    detail: Optional[str] = None
