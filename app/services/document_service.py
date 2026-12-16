from __future__ import annotations

import time
import uuid
from pathlib import Path

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.core.config import Settings
from app.database.models import Chunk, Document
from app.services.chunking import chunk_pages
from app.services.document_processor import extract_pages, validate_upload
from app.services.embedding_service import EmbeddingService
from app.services.vector_store import VectorStore
from app.utils.exceptions import DocumentNotFoundError, ExtractionError, FileValidationError
from app.utils.logging import get_logger

logger = get_logger(__name__)


class DocumentService:
    def __init__(
        self,
        settings: Settings,
        embeddings: EmbeddingService,
        vectors: VectorStore,
    ) -> None:
        self.settings = settings
        self.embeddings = embeddings
        self.vectors = vectors

    def upload(self, session: Session, filename: str, content: bytes, content_type: str) -> Document:
        started = time.perf_counter()
        suffix = validate_upload(
            filename,
            content,
            self.settings.allowed_extension_set,
            self.settings.max_upload_bytes,
        )
        document_id = str(uuid.uuid4())
        stored_name = f"{document_id}{suffix}"
        dest = self._safe_upload_path(stored_name)
        dest.write_bytes(content)

        document = Document(
            id=document_id,
            filename=Path(filename).name,
            stored_filename=stored_name,
            content_type=content_type or "application/octet-stream",
            file_size=len(content),
            status="processing",
        )
        session.add(document)
        session.flush()

        try:
            pages = extract_pages(dest, suffix)
            chunks = chunk_pages(pages, self.settings)
            if not chunks:
                raise ExtractionError("No usable text could be extracted from the document.")
            chunk_models: list[Chunk] = []
            texts: list[str] = []
            for item in chunks:
                chunk_id = str(uuid.uuid4())
                chunk_models.append(
                    Chunk(
                        id=chunk_id,
                        document_id=document_id,
                        page_number=item.page_number,
                        chunk_index=item.chunk_index,
                        text=item.text,
                    )
                )
                texts.append(item.text)
            vectors = self.embeddings.embed_texts(texts)
            session.add_all(chunk_models)
            self.vectors.add([c.id for c in chunk_models], vectors)
            document.page_count = max(p for p, _ in pages)
            document.chunk_count = len(chunk_models)
            document.status = "ready"
            document.processing_time_ms = int((time.perf_counter() - started) * 1000)
            session.flush()
            logger.info(
                "Indexed document %s (%s chunks, %s ms)",
                document.filename,
                document.chunk_count,
                document.processing_time_ms,
            )
            return document
        except Exception as exc:
            document.status = "failed"
            document.error_message = "Document processing failed."
            session.flush()
            dest.unlink(missing_ok=True)
            if isinstance(exc, (ExtractionError, FileValidationError)):
                raise
            logger.exception("Unexpected processing error for %s", filename)
            raise ExtractionError("The document could not be processed.") from exc

    def list_documents(self, session: Session) -> list[Document]:
        return list(session.execute(select(Document).order_by(Document.created_at.desc())).scalars())

    def get_document(self, session: Session, document_id: str) -> Document:
        document = session.get(Document, document_id)
        if document is None:
            raise DocumentNotFoundError(document_id)
        return document

    def delete_document(self, session: Session, document_id: str) -> None:
        document = self.get_document(session, document_id)
        chunk_ids = set(
            session.execute(select(Chunk.id).where(Chunk.document_id == document_id)).scalars().all()
        )
        path = self._safe_upload_path(document.stored_filename)
        session.delete(document)
        session.flush()
        self.vectors.remove_chunk_ids(chunk_ids)
        path.unlink(missing_ok=True)

    def stats(self, session: Session) -> dict:
        doc_count = session.execute(select(func.count(Document.id))).scalar_one()
        chunk_count = session.execute(select(func.count(Chunk.id))).scalar_one()
        uploads = sum(p.stat().st_size for p in self.settings.uploads_dir.glob("*") if p.is_file())
        indexes = sum(p.stat().st_size for p in self.settings.indexes_dir.glob("*") if p.is_file())
        metadata = sum(p.stat().st_size for p in self.settings.metadata_dir.glob("*") if p.is_file())
        return {
            "documents": int(doc_count),
            "chunks": int(chunk_count),
            "index_vectors": self.vectors.size,
            "index_backend": self.vectors.backend_name,
            "embedding_dimension": self.embeddings.dimension,
            "storage": {
                "uploads_bytes": uploads,
                "indexes_bytes": indexes,
                "metadata_bytes": metadata,
            },
        }

    def _safe_upload_path(self, stored_filename: str) -> Path:
        uploads = self.settings.uploads_dir.resolve()
        path = (uploads / stored_filename).resolve()
        if path.parent != uploads:
            raise FileValidationError("Invalid storage path.")
        return path
