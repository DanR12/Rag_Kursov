"""Fixed-size and heading-aware Markdown chunking."""

import re
from dataclasses import dataclass

from app.ingestion.loader import Document


@dataclass
class Chunk:
    text: str
    chunk_id: str
    metadata: dict[str, str | int]


def _window_text(text: str, size: int, overlap: int) -> list[str]:
    if size <= 0 or overlap < 0 or overlap >= size:
        raise ValueError("chunk_size must be positive and overlap must be in [0, chunk_size)")
    text = text.strip()
    if not text:
        return []
    step = size - overlap
    return [part.strip() for start in range(0, len(text), step) if (part := text[start : start + size].strip())]


def fixed_size_chunks(documents: list[Document], chunk_size: int = 1000, overlap: int = 150) -> list[Chunk]:
    chunks = []
    for document in documents:
        for index, text in enumerate(_window_text(document.text, chunk_size, overlap)):
            metadata = {**document.metadata, "chunk_index": index, "chunking": "fixed"}
            chunks.append(Chunk(text=text, chunk_id=f"{document.source}::fixed::{index}", metadata=metadata))
    return chunks


def markdown_chunks(documents: list[Document], chunk_size: int = 1000, overlap: int = 150) -> list[Chunk]:
    """Keep Markdown sections intact where possible, splitting oversized sections."""
    chunks = []
    for document in documents:
        headings: list[tuple[int, str]] = []
        sections: list[tuple[str, list[str]]] = []
        body: list[str] = []

        def flush() -> None:
            if body:
                title = " > ".join(title for _, title in headings)
                sections.append((title, body.copy()))
                body.clear()

        for line in document.text.splitlines():
            match = re.match(r"^(#{1,6})\s+(.+?)\s*#*\s*$", line)
            if match:
                flush()
                level, title = len(match.group(1)), match.group(2).strip()
                headings[:] = [(depth, name) for depth, name in headings if depth < level]
                headings.append((level, title))
            else:
                body.append(line)
        flush()

        chunk_index = 0
        for title, lines in sections:
            content = "\n".join(([title] if title else []) + lines).strip()
            for text in _window_text(content, chunk_size, overlap):
                metadata = {**document.metadata, "chunk_index": chunk_index, "chunking": "markdown"}
                if title:
                    metadata["heading"] = title
                chunks.append(Chunk(text=text, chunk_id=f"{document.source}::markdown::{chunk_index}", metadata=metadata))
                chunk_index += 1
    return chunks


class DocumentChunker:
    """Text-oriented chunking helpers for standalone and experimental use."""

    @staticmethod
    def fixed_size_chunking(text: str, chunk_size: int = 500, overlap: int = 50) -> list[str]:
        if chunk_size <= 0 or overlap < 0 or overlap >= chunk_size:
            raise ValueError("chunk_size must be positive and overlap must be in [0, chunk_size)")
        words = text.split()
        step = chunk_size - overlap
        chunks = []
        for start in range(0, len(words), step):
            chunks.append(" ".join(words[start : start + chunk_size]))
            if start + chunk_size >= len(words):
                break
        return chunks

    @staticmethod
    def markdown_structural_chunking(
        text: str, max_chunk_size: int = 800
    ) -> list[dict[str, str]]:
        if max_chunk_size <= 0:
            raise ValueError("max_chunk_size must be positive")

        sections: list[tuple[str, list[str]]] = []
        current_header = "General"
        current_content: list[str] = []

        def flush() -> None:
            if current_content:
                sections.append((current_header, current_content.copy()))
                current_content.clear()

        for line in text.splitlines():
            match = re.match(r"^(#{1,4})\s+(.+?)\s*#*\s*$", line.strip())
            if match:
                flush()
                current_header = match.group(2).strip()
            else:
                current_content.append(line)
        flush()

        chunks: list[dict[str, str]] = []
        for header, lines in sections:
            content = "\n".join(lines).strip()
            words = content.split()
            if not words:
                continue
            overlap = 100 if max_chunk_size > 100 else 0
            step = max_chunk_size - overlap
            for start in range(0, len(words), step):
                part = " ".join(words[start : start + max_chunk_size])
                title = header if start == 0 else f"{header} (cont.)"
                chunks.append({"section": header, "content": f"## {title}\n{part}"})
                if start + max_chunk_size >= len(words):
                    break
        return chunks