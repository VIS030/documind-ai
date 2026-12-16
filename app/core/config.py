from functools import lru_cache
from pathlib import Path

from pydantic import AliasChoices, Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


PROJECT_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=str(PROJECT_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "DocuMind AI"
    app_version: str = "1.0.0"
    debug: bool = False
    host: str = "127.0.0.1"
    port: int = 8000
    testing: bool = False

    storage_dir: Path = Field(default=PROJECT_ROOT / "storage")
    max_upload_bytes: int = 10 * 1024 * 1024
    allowed_extensions: str = ".pdf,.docx"

    chunk_size: int = 600
    chunk_overlap: int = 120

    embedding_model: str = "all-MiniLM-L6-v2"
    embedding_batch_size: int = 16

    top_k: int = 4
    similarity_threshold: float = 0.25

    ollama_base_url: str = "http://127.0.0.1:11434"
    ollama_model: str = "qwen2.5:1.5b"
    ollama_timeout_seconds: float = Field(
        default=120.0,
        validation_alias=AliasChoices("OLLAMA_TIMEOUT", "OLLAMA_TIMEOUT_SECONDS"),
    )
    llm_temperature: float = 0.1
    llm_max_tokens: int = 512

    @field_validator("storage_dir", mode="before")
    @classmethod
    def resolve_storage_dir(cls, value: str | Path) -> Path:
        path = Path(value)
        if not path.is_absolute():
            path = PROJECT_ROOT / path
        return path

    @property
    def uploads_dir(self) -> Path:
        return self.storage_dir / "uploads"

    @property
    def indexes_dir(self) -> Path:
        return self.storage_dir / "indexes"

    @property
    def metadata_dir(self) -> Path:
        return self.storage_dir / "metadata"

    @property
    def sqlite_path(self) -> Path:
        return self.metadata_dir / "documind.db"

    @property
    def faiss_index_path(self) -> Path:
        return self.indexes_dir / "index.faiss"

    @property
    def vector_meta_path(self) -> Path:
        return self.indexes_dir / "vectors.npz"

    @property
    def allowed_extension_set(self) -> set[str]:
        return {ext.strip().lower() for ext in self.allowed_extensions.split(",") if ext.strip()}

    def ensure_directories(self) -> None:
        self.uploads_dir.mkdir(parents=True, exist_ok=True)
        self.indexes_dir.mkdir(parents=True, exist_ok=True)
        self.metadata_dir.mkdir(parents=True, exist_ok=True)


@lru_cache
def get_settings() -> Settings:
    settings = Settings()
    settings.ensure_directories()
    return settings
