"""Persistent ChromaDB vector storage."""

from typing import Any

import chromadb

from app.embeddings.embedder import Embedder
from app.ingestion.chunker import Chunk


class VectorStore:
    def __init__(self, embedder: Embedder, path: str, collection_name: str = "technical_docs") -> None:
        self.embedder = embedder
        self.client = chromadb.PersistentClient(path=path)
        self.collection_name = collection_name
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def add_chunks(self, chunks: list[Chunk | dict[str, Any]]) -> None:
        if not chunks:
            return
        ids = []
        texts = []
        metadatas = []
        for chunk in chunks:
            if isinstance(chunk, Chunk):
                ids.append(chunk.chunk_id)
                texts.append(chunk.text)
                metadatas.append(chunk.metadata)
            else:
                ids.append(chunk["id"])
                texts.append(chunk["content"])
                metadata = dict(chunk.get("metadata", {}))
                for key in ("doc_name", "section"):
                    if key in chunk:
                        metadata[key] = chunk[key]
                metadatas.append(metadata)
        self.collection.upsert(
            ids=ids,
            documents=texts,
            metadatas=metadatas,
            embeddings=self.embedder.embed_documents(texts),
        )

    def clear(self) -> None:
        self.reset_collection()

    def reset_collection(self) -> None:
        self.client.delete_collection(name=self.collection_name)
        self.collection = self.client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def query(self, query_text: str, n_results: int = 5) -> list[dict[str, Any]]:
        count = self.collection.count()
        if count == 0 or n_results <= 0:
            return []
        result = self.collection.query(
            query_embeddings=[self.embedder.embed_query(query_text)],
            n_results=min(n_results, count),
            include=["documents", "metadatas", "distances"],
        )
        return [
            {
                "id": chunk_id,
                "content": text,
                "metadata": metadata or {},
                "score": 1.0 - distance,
            }
            for chunk_id, text, metadata, distance in zip(
                result["ids"][0], result["documents"][0], result["metadatas"][0], result["distances"][0]
            )
        ]

    def search(self, query: str, top_k: int = 5) -> list[dict[str, Any]]:
        return [
            {**hit, "text": hit["content"]}
            for hit in self.query(query, top_k)
        ]


class ChromaVectorStore(VectorStore):
    """Compatibility constructor and API for ChromaDB vector storage."""

    def __init__(self, persist_dir: str, collection_name: str, embedder: Embedder) -> None:
        super().__init__(embedder, persist_dir, collection_name)