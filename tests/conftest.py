from __future__ import annotations

from collections.abc import Iterator
from io import BytesIO
from pathlib import Path

import pymupdf
import pytest
from docx import Document as DocxDocument
from fastapi.testclient import TestClient

from app.core.config import get_settings
from app.main import create_app, create_container
from app.services.llm_service import LLMService


def make_pdf_bytes(text: str, pages: list[str] | None = None) -> bytes:
    doc = pymupdf.open()
    contents = pages if pages is not None else [text]
    for page_text in contents:
        page = doc.new_page()
        page.insert_text((72, 72), page_text)
    buffer = BytesIO()
    doc.save(buffer)
    doc.close()
    return buffer.getvalue()


def make_docx_bytes(text: str) -> bytes:
    document = DocxDocument()
    document.add_paragraph(text)
    buffer = BytesIO()
    document.save(buffer)
    return buffer.getvalue()


def make_empty_pdf_bytes() -> bytes:
    doc = pymupdf.open()
    doc.new_page()
    buffer = BytesIO()
    doc.save(buffer)
    doc.close()
    return buffer.getvalue()


@pytest.fixture
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[TestClient]:
    monkeypatch.setenv("TESTING", "true")
    monkeypatch.setenv("STORAGE_DIR", str(tmp_path))
    monkeypatch.setenv("SIMILARITY_THRESHOLD", "0.05")
    monkeypatch.setenv("TOP_K", "4")
    monkeypatch.setenv("CHUNK_SIZE", "400")
    monkeypatch.setenv("CHUNK_OVERLAP", "40")
    get_settings.cache_clear()

    application = create_app()
    container = create_container()

    def fake_llm(prompt: str) -> str:
        if "(no relevant document excerpts were retrieved)" in prompt:
            return "The answer was not found in the uploaded documents."
        return (
            "Employees are entitled to 20 paid leaves annually. "
            "Source: company_policy.pdf, page 1."
        )

    container.llm = LLMService(container.settings, generate_fn=fake_llm)
    application.state.container = container

    with TestClient(application) as test_client:
        yield test_client

    get_settings.cache_clear()


@pytest.fixture
def client_without_llm(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[TestClient]:
    monkeypatch.setenv("TESTING", "true")
    monkeypatch.setenv("STORAGE_DIR", str(tmp_path / "nollm"))
    monkeypatch.setenv("SIMILARITY_THRESHOLD", "0.05")
    monkeypatch.setenv("OLLAMA_BASE_URL", "http://127.0.0.1:9")
    get_settings.cache_clear()

    application = create_app()
    container = create_container()
    container.llm = LLMService(container.settings)
    application.state.container = container

    with TestClient(application) as test_client:
        yield test_client

    get_settings.cache_clear()
