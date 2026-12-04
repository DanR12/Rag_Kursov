"""BM25 sparse retrieval over the loaded chunks."""

import re
from typing import Any

from rank_bm25 import BM25Okapi

from app.ingestion.chunker import Chunk


def tokenize(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower(), flags=re.UNICODE)


class BM25Search:
    def __init__(self, chunks: list[Chunk]) -> None:
        self.chunks = chunks
        self.index = BM25Okapi([tokenize(chunk.text) for chunk in chunks]) if chunks else None

    def search(self, query: str, top_k: int = 5) -> list[dict[str, Any]]:
        if self.index is None:
            return []
        scores = self.index.get_scores(tokenize(query))
        ranked = sorted(enumerate(scores), key=lambda item: (-item[1], item[0]))[:top_k]
        return [
            {
                "id": self.chunks[index].chunk_id,
                "text": self.chunks[index].text,
                "metadata": self.chunks[index].metadata,
                "score": float(score),
            }
            for index, score in ranked
        ]