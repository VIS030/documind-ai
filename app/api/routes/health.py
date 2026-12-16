from fastapi import APIRouter, Depends, Request

from app.api.deps import get_state
from app.core.state import AppState
from app.schemas.document import HealthResponse, HealthServiceStatus, RootResponse

router = APIRouter(tags=["System"])


@router.get("/", response_model=RootResponse, summary="Application information")
def root(request: Request) -> RootResponse:
    settings = request.app.state.container.settings
    return RootResponse(
        name=settings.app_name,
        version=settings.app_version,
        status="running",
        docs_url="/docs",
    )


@router.get("/health", response_model=HealthResponse, summary="Service health")
def health(state: AppState = Depends(get_state)) -> HealthResponse:
    storage_ok = (
        state.settings.uploads_dir.exists()
        and state.settings.indexes_dir.exists()
        and state.settings.metadata_dir.exists()
        and state.settings.sqlite_path.exists()
    )
    embed_ok, embed_detail = state.embeddings.health()
    ollama_ok, ollama_detail = state.llm.available()

    storage = HealthServiceStatus(
        available=storage_ok,
        detail="Storage directories and SQLite are available" if storage_ok else "Storage is not initialized",
    )
    embedding = HealthServiceStatus(available=embed_ok, detail=embed_detail)
    ollama = HealthServiceStatus(available=ollama_ok, detail=ollama_detail)
    api = HealthServiceStatus(available=True, detail="API is running")

    if storage_ok and embed_ok and ollama_ok:
        status = "ok"
    elif storage_ok and embed_ok:
        status = "degraded"
    else:
        status = "unavailable"

    return HealthResponse(
        status=status,
        api=api,
        storage=storage,
        embedding_model=embedding,
        ollama=ollama,
    )
