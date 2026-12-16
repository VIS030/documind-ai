from pydantic import BaseModel, Field


class AskRequest(BaseModel):
    question: str = Field(
        ...,
        min_length=3,
        max_length=2000,
        examples=["What is the company's leave policy?"],
    )
    document_ids: list[str] | None = Field(
        default=None,
        description="Optional document IDs to restrict search. Omit to search all documents.",
    )
    top_k: int | None = Field(default=None, ge=1, le=20)


class Source(BaseModel):
    document_id: str
    filename: str
    page_number: int
    score: float | None = None


class RetrievedChunk(BaseModel):
    chunk_id: str
    document_id: str
    filename: str
    page_number: int
    score: float
    text: str


class RetrievalInfo(BaseModel):
    top_k: int
    chunks_retrieved: int
    similarity_threshold: float


class PerformanceInfo(BaseModel):
    retrieval_time_ms: float
    generation_time_ms: float
    total_time_ms: float


class AskResponse(BaseModel):
    success: bool = True
    question: str
    answer: str
    sources: list[Source]
    retrieved_chunks: list[RetrievedChunk]
    retrieval: RetrievalInfo
    performance: PerformanceInfo
    llm_used: bool
