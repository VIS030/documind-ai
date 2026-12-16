from datetime import datetime

from pydantic import BaseModel, Field


class DocumentSummary(BaseModel):
    document_id: str
    filename: str
    upload_date: datetime
    status: str
    page_count: int = 0
    chunk_count: int = 0


class DocumentDetail(DocumentSummary):
    content_type: str
    file_size: int
    processing_time_ms: int | None = None
    error_message: str | None = None


class UploadResponse(BaseModel):
    success: bool = True
    document_id: str
    filename: str
    page_count: int
    chunk_count: int
    status: str
    processing_time_ms: int


class DeleteResponse(BaseModel):
    success: bool = True
    document_id: str
    message: str = "Document and associated vectors were deleted."


class DocumentListResponse(BaseModel):
    success: bool = True
    count: int
    documents: list[DocumentSummary]


class ErrorResponse(BaseModel):
    success: bool = False
    code: str
    message: str


class HealthServiceStatus(BaseModel):
    available: bool
    detail: str


class HealthResponse(BaseModel):
    status: str = Field(description="ok, degraded, or unavailable")
    api: HealthServiceStatus
    storage: HealthServiceStatus
    embedding_model: HealthServiceStatus
    ollama: HealthServiceStatus


class RootResponse(BaseModel):
    name: str
    version: str
    status: str
    docs_url: str = "/docs"
    description: str = "Enterprise Document Intelligence Engine (RAG)"


class StatsResponse(BaseModel):
    success: bool = True
    documents: int
    chunks: int
    index_vectors: int
    index_backend: str
    embedding_dimension: int
    storage: dict[str, int]
