"""Load Markdown and plain-text files from the local corpus."""

from dataclasses import dataclass
from pathlib import Path


@dataclass
class Document:
    text: str
    source: str
    metadata: dict[str, str]


def load_documents(directory: str | Path) -> list[Document]:
    """Recursively load non-empty .md and .txt files in stable path order."""
    root = Path(directory)
    if not root.exists():
        return []

    documents = []
    for path in sorted((*root.rglob("*.md"), *root.rglob("*.txt"))):
        text = path.read_text(encoding="utf-8-sig").strip()
        if text:
            source = path.relative_to(root).as_posix()
            documents.append(Document(text=text, source=source, metadata={"source": source}))
    return documents


class DocumentLoader:
    """Dictionary-based loader API for a single directory."""

    @staticmethod
    def load_directory(directory_path: str | Path) -> list[dict[str, str]]:
        root = Path(directory_path)
        if not root.exists():
            return []

        documents = []
        for path in sorted(root.iterdir()):
            if path.is_file() and path.suffix.lower() in {".md", ".txt"}:
                content = path.read_text(encoding="utf-8-sig").strip()
                if content:
                    documents.append({"doc_name": path.name, "content": content})
        return documents