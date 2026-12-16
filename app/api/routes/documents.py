from fastapi import APIRouter, Depends, File, UploadFile, status
from sqlalchemy.orm import Session

from app.api.deps import get_state
from app.core.state import AppState
from app.database.connection import get_session
from app.schemas.document import (
    DeleteResponse,
    DocumentDetail,
    DocumentListResponse,
    DocumentSummary,
    ErrorResponse,
    UploadResponse,
)
from app.utils.exceptions import FileValidationError

router = APIRouter(prefix="/api/v1/documents", tags=["Documents"])


def _summary(document) -> DocumentSummary:
    return DocumentSummary(
        document_id=document.id,
        filename=document.filename,
        upload_date=document.created_at,
        status=document.status,
        page_count=document.page_count,
        chunk_count=document.chunk_count,
    )


@router.post(
    "/upload",
    response_model=UploadResponse,
    status_code=status.HTTP_201_CREATED,
    responses={400: {"model": ErrorResponse}, 422: {"model": ErrorResponse}},
    summary="Upload a PDF or DOCX document",
)
async def upload_document(
    file: UploadFile = File(..., description="PDF or DOCX file"),
    session: Session = Depends(get_session),
    state: AppState = Depends(get_state),
) -> UploadResponse:
    content = await file.read()
    if file.filename is None:
        raise FileValidationError("A filename is required.")
    document = state.documents.upload(session, file.filename, content, file.content_type or "")
    return UploadResponse(
        document_id=document.id,
        filename=document.filename,
        page_count=document.page_count,
        chunk_count=document.chunk_count,
        status=document.status,
        processing_time_ms=document.processing_time_ms or 0,
    )


@router.get(
    "",
    response_model=DocumentListResponse,
    summary="List uploaded documents",
)
def list_documents(
    session: Session = Depends(get_session),
    state: AppState = Depends(get_state),
) -> DocumentListResponse:
    documents = state.documents.list_documents(session)
    items = [_summary(doc) for doc in documents]
    return DocumentListResponse(count=len(items), documents=items)


@router.get(
    "/{document_id}",
    response_model=DocumentDetail,
    responses={404: {"model": ErrorResponse}},
    summary="Get document details",
)
def get_document(
    document_id: str,
    session: Session = Depends(get_session),
    state: AppState = Depends(get_state),
) -> DocumentDetail:
    document = state.documents.get_document(session, document_id)
    return DocumentDetail(
        **_summary(document).model_dump(),
        content_type=document.content_type,
        file_size=document.file_size,
        processing_time_ms=document.processing_time_ms,
        error_message=document.error_message,
    )


@router.delete(
    "/{document_id}",
    response_model=DeleteResponse,
    responses={404: {"model": ErrorResponse}},
    summary="Delete a document and its vectors",
)
def delete_document(
    document_id: str,
    session: Session = Depends(get_session),
    state: AppState = Depends(get_state),
) -> DeleteResponse:
    state.documents.delete_document(session, document_id)
    return DeleteResponse(document_id=document_id)
