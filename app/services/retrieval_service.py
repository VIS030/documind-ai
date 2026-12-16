from __future__ import annotations

from dataclasses import dataclass

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.config import Settings
from app.database.models import Chunk, Document
from app.services.embedding_service import EmbeddingService
from app.services.vector_store import VectorStore


@dataclass
class RetrievedItem:
    chunk_id: str
    document_id: str
    filename: str
    page_number: int
    text: str
    score: float


class RetrievalService:
    def __init__(
        self,
        settings: Settings,
        embeddings: EmbeddingService,
        vectors: VectorStore,
    ) -> None:
        self.settings = settings
        self.embeddings = embeddings
        self.vectors = vectors

    def retrieve(
        self,
        session: Session,
        question: str,
        top_k: int | None = None,
        document_ids: list[str] | None = None,
    ) -> list[RetrievedItem]:
        k = top_k or self.settings.top_k
        query_vec = self.embeddings.embed_texts([question])[0]
        allowed: set[str] | None = None
        if document_ids:
            rows = session.execute(
                select(Chunk.id).where(Chunk.document_id.in_(document_ids))
            ).scalars().all()
            allowed = set(rows)
            if not allowed:
                return []
        hits = self.vectors.search(query_vec, top_k=k, allowed_chunk_ids=allowed)
        if not hits:
            return []
        chunk_ids = [h.chunk_id for h in hits]
        score_map = {h.chunk_id: h.score for h in hits}
        records = session.execute(
            select(Chunk, Document.filename)
            .join(Document, Document.id == Chunk.document_id)
            .where(Chunk.id.in_(chunk_ids))
        ).all()
        by_id = {chunk.id: (chunk, filename) for chunk, filename in records}
        items: list[RetrievedItem] = []
        for chunk_id in chunk_ids:
            packed = by_id.get(chunk_id)
            if packed is None:
                continue
            chunk, filename = packed
            score = score_map[chunk_id]
            if score < self.settings.similarity_threshold:
                continue
            items.append(
                RetrievedItem(
                    chunk_id=chunk.id,
                    document_id=chunk.document_id,
                    filename=filename,
                    page_number=chunk.page_number,
                    text=chunk.text,
                    score=round(score, 4),
                )
            )
        return items
