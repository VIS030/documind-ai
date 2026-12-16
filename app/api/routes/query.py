import time

from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from app.api.deps import get_state
from app.core.state import AppState
from app.database.connection import get_session
from app.database.models import Document
from app.schemas.document import ErrorResponse
from app.schemas.query import (
    AskRequest,
    AskResponse,
    PerformanceInfo,
    RetrievalInfo,
    RetrievedChunk,
    Source,
)
from app.utils.exceptions import DocumentNotFoundError, LLMUnavailableError

router = APIRouter(prefix="/api/v1", tags=["Question Answering"])

NOT_FOUND_ANSWER = (
    "The answer was not found in the uploaded documents. "
    "Try rephrasing the question or uploading a document that contains this information."
)


@router.post(
    "/ask",
    response_model=AskResponse,
    responses={404: {"model": ErrorResponse}, 503: {"model": ErrorResponse}},
    summary="Ask a question about uploaded documents",
)
def ask_question(
    payload: AskRequest,
    session: Session = Depends(get_session),
    state: AppState = Depends(get_state),
) -> AskResponse:
    started = time.perf_counter()
    if payload.document_ids:
        for doc_id in payload.document_ids:
            if session.get(Document, doc_id) is None:
                raise DocumentNotFoundError(doc_id)

    retrieval_started = time.perf_counter()
    items = state.retrieval.retrieve(
        session,
        payload.question,
        top_k=payload.top_k,
        document_ids=payload.document_ids,
    )
    retrieval_ms = (time.perf_counter() - retrieval_started) * 1000

    context_blocks = [
        f"[Source: {item.filename} | page {item.page_number} | document_id={item.document_id}]\n{item.text}"
        for item in items
    ]

    generation_started = time.perf_counter()
    llm_used = False
    if not items:
        answer = NOT_FOUND_ANSWER
        generation_ms = 0.0
    else:
        ok, _detail = state.llm.available()
        if not ok and not state.llm.is_mocked:
            raise LLMUnavailableError(
                "Ollama is unavailable, so an answer cannot be generated. "
                "Retrieval succeeded; start Ollama and pull the configured model."
            )
        answer = state.llm.generate(payload.question, context_blocks)
        llm_used = True
        generation_ms = (time.perf_counter() - generation_started) * 1000

    sources: list[Source] = []
    seen: set[tuple[str, int]] = set()
    for item in items:
        key = (item.document_id, item.page_number)
        if key in seen:
            continue
        seen.add(key)
        sources.append(
            Source(
                document_id=item.document_id,
                filename=item.filename,
                page_number=item.page_number,
                score=item.score,
            )
        )

    total_ms = (time.perf_counter() - started) * 1000
    return AskResponse(
        question=payload.question,
        answer=answer,
        sources=sources,
        retrieved_chunks=[
            RetrievedChunk(
                chunk_id=item.chunk_id,
                document_id=item.document_id,
                filename=item.filename,
                page_number=item.page_number,
                score=item.score,
                text=item.text,
            )
            for item in items
        ],
        retrieval=RetrievalInfo(
            top_k=payload.top_k or state.settings.top_k,
            chunks_retrieved=len(items),
            similarity_threshold=state.settings.similarity_threshold,
        ),
        performance=PerformanceInfo(
            retrieval_time_ms=round(retrieval_ms, 2),
            generation_time_ms=round(generation_ms, 2),
            total_time_ms=round(total_ms, 2),
        ),
        llm_used=llm_used,
    )
