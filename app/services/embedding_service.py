from __future__ import annotations

import hashlib
import threading
from abc import ABC, abstractmethod

import numpy as np

from app.core.config import Settings
from app.utils.logging import get_logger

logger = get_logger(__name__)


class EmbeddingBackend(ABC):
    dimension: int

    @abstractmethod
    def embed(self, texts: list[str], batch_size: int) -> np.ndarray:
        raise NotImplementedError

    @property
    def name(self) -> str:
        return self.__class__.__name__

    @property
    def available(self) -> bool:
        return True


class HashEmbeddingBackend(EmbeddingBackend):
    """Deterministic CPU embeddings used in tests and as a last-resort fallback."""

    def __init__(self, dimension: int = 384) -> None:
        self.dimension = dimension

    @property
    def name(self) -> str:
        return "hash-fallback"

    def embed(self, texts: list[str], batch_size: int) -> np.ndarray:  # noqa: ARG002
        vectors = np.zeros((len(texts), self.dimension), dtype=np.float32)
        for i, text in enumerate(texts):
            tokens = text.lower().split()
            if not tokens:
                continue
            for token in tokens:
                digest = hashlib.sha256(token.encode("utf-8")).digest()
                idx = int.from_bytes(digest[:4], "little") % self.dimension
                sign = 1.0 if digest[4] % 2 == 0 else -1.0
                vectors[i, idx] += sign
            norm = np.linalg.norm(vectors[i])
            if norm > 0:
                vectors[i] /= norm
        return vectors


class SentenceTransformerBackend(EmbeddingBackend):
    def __init__(self, model_name: str) -> None:
        from sentence_transformers import SentenceTransformer

        logger.info("Loading embedding model %s (CPU)", model_name)
        self._model = SentenceTransformer(model_name, device="cpu")
        self.dimension = int(self._model.get_sentence_embedding_dimension())
        self._model_name = model_name

    @property
    def name(self) -> str:
        return self._model_name

    def embed(self, texts: list[str], batch_size: int) -> np.ndarray:
        vectors = self._model.encode(
            texts,
            batch_size=batch_size,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return np.asarray(vectors, dtype=np.float32)


class EmbeddingService:
    def __init__(self, settings: Settings, backend: EmbeddingBackend | None = None) -> None:
        self.settings = settings
        self._lock = threading.Lock()
        self._backend = backend
        self._load_error: str | None = None
        if backend is None and settings.testing:
            self._backend = HashEmbeddingBackend()

    @property
    def backend(self) -> EmbeddingBackend:
        if self._backend is None:
            with self._lock:
                if self._backend is None:
                    try:
                        self._backend = SentenceTransformerBackend(self.settings.embedding_model)
                        self._load_error = None
                    except Exception as exc:
                        self._load_error = str(exc)
                        logger.warning("Falling back to hash embeddings: %s", exc)
                        self._backend = HashEmbeddingBackend()
        return self._backend

    @property
    def dimension(self) -> int:
        return self.backend.dimension

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dimension), dtype=np.float32)
        with self._lock:
            vectors = self.backend.embed(texts, self.settings.embedding_batch_size)
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return (vectors / norms).astype(np.float32)

    def health(self) -> tuple[bool, str]:
        try:
            backend = self.backend
            if self._load_error and isinstance(backend, HashEmbeddingBackend):
                return False, f"Embedding model unavailable ({self._load_error}). Using fallback."
            sample = self.embed_texts(["health check"])
            if sample.shape != (1, backend.dimension):
                return False, "Embedding output shape is unexpected."
            return True, f"Ready ({backend.name}, dim={backend.dimension})"
        except Exception as exc:
            return False, f"Embedding model failed: {exc}"
