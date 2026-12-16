from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from time import perf_counter

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from app.api.routes import documents, health, query, stats
from app.core.config import get_settings
from app.core.state import AppState
from app.database.connection import init_engine
from app.services.document_service import DocumentService
from app.services.embedding_service import EmbeddingService
from app.services.llm_service import LLMService
from app.services.retrieval_service import RetrievalService
from app.services.vector_store import VectorStore
from app.utils.exceptions import DocuMindError
from app.utils.logging import configure_logging, get_logger

logger = get_logger(__name__)


def create_container() -> AppState:
    settings = get_settings()
    init_engine(settings)
    embeddings = EmbeddingService(settings)
    vectors = VectorStore(settings, dimension=embeddings.dimension)
    documents_service = DocumentService(settings, embeddings, vectors)
    retrieval = RetrievalService(settings, embeddings, vectors)
    llm = LLMService(settings)
    return AppState(
        settings=settings,
        embeddings=embeddings,
        vectors=vectors,
        documents=documents_service,
        retrieval=retrieval,
        llm=llm,
    )


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    settings = get_settings()
    configure_logging(settings.debug)
    logger.info("Starting %s v%s", settings.app_name, settings.app_version)
    if not hasattr(app.state, "container"):
        app.state.container = create_container()
    yield


def create_app() -> FastAPI:
    settings = get_settings()
    application = FastAPI(
        title="DocuMind AI",
        description=(
            "Enterprise Document Intelligence Engine. Upload PDF/DOCX files, "
            "index them with embeddings + FAISS, and ask grounded questions via a local Ollama LLM."
        ),
        version=settings.app_version,
        lifespan=lifespan,
        docs_url="/docs",
        redoc_url="/redoc",
    )

    @application.middleware("http")
    async def log_requests(request: Request, call_next):
        started = perf_counter()
        response = await call_next(request)
        elapsed_ms = (perf_counter() - started) * 1000
        logger.info(
            "%s %s -> %s (%.1f ms)",
            request.method,
            request.url.path,
            response.status_code,
            elapsed_ms,
        )
        return response

    @application.exception_handler(DocuMindError)
    async def handle_app_error(_request: Request, exc: DocuMindError) -> JSONResponse:
        return JSONResponse(
            status_code=exc.status_code,
            content={"success": False, "code": exc.code, "message": exc.message},
        )

    @application.exception_handler(RequestValidationError)
    async def handle_validation(_request: Request, exc: RequestValidationError) -> JSONResponse:
        return JSONResponse(
            status_code=422,
            content={"success": False, "code": "validation_error", "message": "Request validation failed."},
        )

    @application.exception_handler(StarletteHTTPException)
    async def handle_http(_request: Request, exc: StarletteHTTPException) -> JSONResponse:
        return JSONResponse(
            status_code=exc.status_code,
            content={"success": False, "code": "http_error", "message": str(exc.detail)},
        )

    @application.exception_handler(Exception)
    async def handle_unexpected(_request: Request, exc: Exception) -> JSONResponse:
        logger.exception("Unhandled error")
        return JSONResponse(
            status_code=500,
            content={"success": False, "code": "internal_error", "message": "An unexpected error occurred."},
        )

    application.include_router(health.router)
    application.include_router(documents.router)
    application.include_router(query.router)
    application.include_router(stats.router)
    return application


app = create_app()
