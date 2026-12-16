from pathlib import Path

import pymupdf
from docx import Document as DocxDocument

from app.utils.exceptions import ExtractionError, FileValidationError


PDF_MAGIC = b"%PDF"
DOCX_MAGIC = b"PK\x03\x04"


def validate_upload(filename: str, content: bytes, allowed_extensions: set[str], max_bytes: int) -> str:
    if not filename or ".." in filename.replace("\\", "/") or "/" in filename.replace("\\", "/"):
        raise FileValidationError("Invalid filename.")
    suffix = Path(filename).suffix.lower()
    if suffix not in allowed_extensions:
        raise FileValidationError(f"Unsupported file type '{suffix}'. Allowed: {', '.join(sorted(allowed_extensions))}.")
    if len(content) == 0:
        raise FileValidationError("The uploaded file is empty.")
    if len(content) > max_bytes:
        raise FileValidationError(f"File exceeds the maximum size of {max_bytes} bytes.")
    if suffix == ".pdf" and not content.startswith(PDF_MAGIC):
        raise FileValidationError("File content is not a valid PDF.")
    if suffix == ".docx" and not content.startswith(DOCX_MAGIC):
        raise FileValidationError("File content is not a valid DOCX archive.")
    return suffix


def extract_pages(path: Path, suffix: str) -> list[tuple[int, str]]:
    try:
        if suffix == ".pdf":
            return _extract_pdf(path)
        if suffix == ".docx":
            return _extract_docx(path)
        raise ExtractionError(f"Unsupported extraction type '{suffix}'.")
    except ExtractionError:
        raise
    except Exception as exc:
        raise ExtractionError("The document could not be processed. It may be corrupted.") from exc


def _extract_pdf(path: Path) -> list[tuple[int, str]]:
    pages: list[tuple[int, str]] = []
    with pymupdf.open(path) as doc:
        if doc.is_encrypted:
            raise ExtractionError("Encrypted PDFs are not supported.")
        for index, page in enumerate(doc, start=1):
            pages.append((index, page.get_text("text") or ""))
    if not pages:
        raise ExtractionError("The PDF contains no pages.")
    return pages


def _extract_docx(path: Path) -> list[tuple[int, str]]:
    document = DocxDocument(str(path))
    paragraphs = [p.text.strip() for p in document.paragraphs if p.text and p.text.strip()]
    for table in document.tables:
        for row in table.rows:
            cells = [cell.text.strip() for cell in row.cells if cell.text and cell.text.strip()]
            if cells:
                paragraphs.append(" | ".join(cells))
    if not paragraphs:
        raise ExtractionError("The DOCX document contains no extractable text.")
    # python-docx does not expose reliable page numbers; treat the file as a single logical page.
    return [(1, "\n".join(paragraphs))]
