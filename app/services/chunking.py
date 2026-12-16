import re
from dataclasses import dataclass

from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.core.config import Settings


@dataclass(frozen=True)
class TextChunk:
    text: str
    page_number: int
    chunk_index: int


def clean_text(text: str) -> str:
    text = text.replace("\x00", " ")
    text = text.replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def chunk_pages(pages: list[tuple[int, str]], settings: Settings) -> list[TextChunk]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
        length_function=len,
    )
    chunks: list[TextChunk] = []
    index = 0
    for page_number, raw in pages:
        cleaned = clean_text(raw)
        if not cleaned:
            continue
        for part in splitter.split_text(cleaned):
            piece = part.strip()
            if len(piece) < 20:
                continue
            chunks.append(TextChunk(text=piece, page_number=page_number, chunk_index=index))
            index += 1
    return chunks
