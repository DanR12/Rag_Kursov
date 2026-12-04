"""Command-line and HTTP interfaces for document ingestion and RAG questions."""

import argparse
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from typing import Any, Literal

from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, Field

from app.config import settings
from app.embeddings.embedder import Embedder
from app.generation.rag_engine import RAGEngine
from app.ingestion.chunker import fixed_size_chunks, markdown_chunks
from app.ingestion.loader import load_documents
from app.retrieval.bm25_search import BM25Search
from app.retrieval.hybrid import HybridRetriever
from app.retrieval.vector_store import VectorStore


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    documents = load_documents(settings.raw_data_dir)
    chunks = markdown_chunks(documents, settings.chunk_size, settings.chunk_overlap)
    embedder = Embedder(settings.embedding_model)
    store = VectorStore(embedder, str(settings.chroma_dir), settings.collection_name)
    store.clear()
    if chunks:
        store.add_chunks(chunks)

    chunk_records = [
        {
            "id": chunk.chunk_id,
            "content": chunk.text,
            "metadata": chunk.metadata,
        }
        for chunk in chunks
    ]
    app.state.rag_engine = RAGEngine(HybridRetriever(store, chunk_records))
    app.state.indexed_chunks = len(chunks)
    yield


app = FastAPI(
    title="Technical Documentation RAG API",
    version="1.0.0",
    lifespan=lifespan,
)


class QueryRequest(BaseModel):
    query: str = Field(min_length=1)
    mode: Literal["dense", "sparse", "hybrid"] = "hybrid"
    top_k: int = Field(default=5, gt=0)


@app.post("/ask")
def ask_documentation(req: QueryRequest, request: Request) -> dict[str, Any]:
    rag_engine = getattr(request.app.state, "rag_engine", None)
    if rag_engine is None:
        raise HTTPException(status_code=503, detail="RAG pipeline is not initialized.")
    return rag_engine.answer(query=req.query, mode=req.mode, top_k=req.top_k)


@app.get("/health")
def health_check(request: Request) -> dict[str, str | int]:
    return {
        "status": "ok",
        "indexed_chunks": getattr(request.app.state, "indexed_chunks", 0),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Local technical-document RAG")
    commands = parser.add_subparsers(dest="command", required=True)
    ingest = commands.add_parser("ingest", help="Load and index documents from data/raw")
    ingest.add_argument("--chunking", choices=("fixed", "markdown"), default="markdown")
    ask = commands.add_parser("ask", help="Ask a question using the indexed corpus")
    ask.add_argument("question")
    ask.add_argument("--mode", choices=("dense", "sparse", "bm25", "hybrid"), default="hybrid")
    ask.add_argument("--chunking", choices=("fixed", "markdown"), default="markdown")
    args = parser.parse_args()

    documents = load_documents(settings.raw_data_dir)
    if not documents:
        parser.error(f"No .md or .txt documents found in {settings.raw_data_dir}")

    chunker = fixed_size_chunks if getattr(args, "chunking", "markdown") == "fixed" else markdown_chunks
    chunks = chunker(documents, settings.chunk_size, settings.chunk_overlap)
    embedder = Embedder(settings.embedding_model)
    store = VectorStore(embedder, str(settings.chroma_dir), settings.collection_name)

    if args.command == "ingest":
        store.clear()
        store.add_chunks(chunks)
        print(f"Indexed {len(chunks)} chunks from {len(documents)} documents.")
        return

    engine = RAGEngine(settings, store, BM25Search(chunks))
    result = engine.answer(args.question, args.mode)
    print(result["answer"])
    if result["sources"]:
        print("\nДжерела:")
        for source in result["sources"]:
            if isinstance(source, dict):
                document = source.get("doc_name") or "невідомо"
                section = source.get("section")
                suffix = f" — {section}" if section else ""
                print(f"- {document}{suffix}")
            else:
                print(f"- {source}")


if __name__ == "__main__":
    main()