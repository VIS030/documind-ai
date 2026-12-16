from dataclasses import dataclass

from app.core.config import Settings
from app.services.document_service import DocumentService
from app.services.embedding_service import EmbeddingService
from app.services.llm_service import LLMService
from app.services.retrieval_service import RetrievalService
from app.services.vector_store import VectorStore


@dataclass
class AppState:
    settings: Settings
    embeddings: EmbeddingService
    vectors: VectorStore
    documents: DocumentService
    retrieval: RetrievalService
    llm: LLMService
