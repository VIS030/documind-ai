from __future__ import annotations

import threading
from dataclasses import dataclass

import numpy as np

from app.core.config import Settings
from app.utils.logging import get_logger

logger = get_logger(__name__)

try:
    import faiss  # type: ignore

    FAISS_AVAILABLE = True
except Exception:  # pragma: no cover - optional on some Python/Windows builds
    faiss = None
    FAISS_AVAILABLE = False


@dataclass
class SearchHit:
    chunk_id: str
    score: float


class VectorStore:
    """Persistent cosine-similarity store (FAISS inner product, NumPy fallback)."""

    def __init__(self, settings: Settings, dimension: int) -> None:
        self.settings = settings
        self.dimension = dimension
        self._lock = threading.Lock()
        self._ids: list[str] = []
        self._vectors = np.zeros((0, dimension), dtype=np.float32)
        self._index = None
        self.backend_name = "faiss" if FAISS_AVAILABLE else "numpy"
        self._load()

    def _new_faiss_index(self):
        index = faiss.IndexFlatIP(self.dimension)
        return index

    def _rebuild_faiss(self) -> None:
        if not FAISS_AVAILABLE:
            self._index = None
            return
        index = self._new_faiss_index()
        if len(self._vectors):
            index.add(self._vectors)
        self._index = index

    def _load(self) -> None:
        path = self.settings.vector_meta_path
        if path.exists():
            data = np.load(path, allow_pickle=True)
            self._ids = [str(x) for x in data["ids"].tolist()]
            self._vectors = data["vectors"].astype(np.float32)
            if self._vectors.ndim != 2 or self._vectors.shape[1] != self.dimension:
                logger.warning("Stored vectors have incompatible dimension; starting empty index.")
                self._ids = []
                self._vectors = np.zeros((0, self.dimension), dtype=np.float32)
        self._rebuild_faiss()
        if FAISS_AVAILABLE and self.settings.faiss_index_path.exists() is False and len(self._ids):
            self._persist()

    def _persist(self) -> None:
        self.settings.indexes_dir.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            self.settings.vector_meta_path,
            ids=np.array(self._ids, dtype=object),
            vectors=self._vectors,
        )
        if FAISS_AVAILABLE and self._index is not None:
            faiss.write_index(self._index, str(self.settings.faiss_index_path))

    def add(self, chunk_ids: list[str], vectors: np.ndarray) -> None:
        if not chunk_ids:
            return
        if vectors.shape != (len(chunk_ids), self.dimension):
            raise ValueError("Embedding matrix shape does not match chunk IDs / dimension.")
        with self._lock:
            self._ids.extend(chunk_ids)
            self._vectors = np.vstack([self._vectors, vectors.astype(np.float32)]) if len(self._vectors) else vectors.astype(np.float32)
            if FAISS_AVAILABLE:
                if self._index is None:
                    self._rebuild_faiss()
                else:
                    self._index.add(vectors.astype(np.float32))
            self._persist()

    def remove_chunk_ids(self, chunk_ids: set[str]) -> None:
        if not chunk_ids:
            return
        with self._lock:
            keep = [i for i, cid in enumerate(self._ids) if cid not in chunk_ids]
            self._ids = [self._ids[i] for i in keep]
            self._vectors = self._vectors[keep] if keep else np.zeros((0, self.dimension), dtype=np.float32)
            self._rebuild_faiss()
            self._persist()

    def search(self, query: np.ndarray, top_k: int, allowed_chunk_ids: set[str] | None = None) -> list[SearchHit]:
        if query.ndim == 1:
            query = query.reshape(1, -1)
        query = query.astype(np.float32)
        with self._lock:
            if not self._ids:
                return []
            fetch = min(max(top_k * 8, top_k), len(self._ids))
            if FAISS_AVAILABLE and self._index is not None and self._index.ntotal > 0:
                scores, indices = self._index.search(query, fetch)
                pairs = [(int(idx), float(score)) for idx, score in zip(indices[0], scores[0]) if idx >= 0]
            else:
                sims = (self._vectors @ query.T).ravel()
                order = np.argsort(-sims)[:fetch]
                pairs = [(int(i), float(sims[i])) for i in order]
        hits: list[SearchHit] = []
        seen: set[str] = set()
        for idx, score in pairs:
            if idx < 0 or idx >= len(self._ids):
                continue
            chunk_id = self._ids[idx]
            if chunk_id in seen:
                continue
            if allowed_chunk_ids is not None and chunk_id not in allowed_chunk_ids:
                continue
            seen.add(chunk_id)
            hits.append(SearchHit(chunk_id=chunk_id, score=score))
            if len(hits) >= top_k:
                break
        return hits

    @property
    def size(self) -> int:
        return len(self._ids)
