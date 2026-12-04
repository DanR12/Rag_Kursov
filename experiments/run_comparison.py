"""Compare vector and hybrid retrieval on the local documentation corpus."""

import json
import time
from pathlib import Path
from typing import Any

from app.config import settings
from app.embeddings.embedder import Embedder
from app.evaluation.metrics import evaluate_retrieval
from app.ingestion.chunker import DocumentChunker
from app.ingestion.loader import load_documents
from app.retrieval.hybrid import HybridRetriever
from app.retrieval.vector_store import VectorStore

SAMPLE_DOCUMENTS = {
    "auth_api.md": (
        "# Authentication & Authorization\n"
        "All API requests must include the `Authorization: Bearer <token>` header.\n"
        "## Token Refresh Flow\n"
        "To refresh an expired access token, send a POST request to `/api/v2/auth/refresh` "
        "with `refresh_token` in JSON body.\n"
        "## Error Codes\n"
        "Status `401 Unauthorized` indicates an invalid or expired token. "
        "Status `403 Forbidden` means insufficient scope permissions."
    ),
    "rate_limits.md": (
        "# Rate Limiting Policy\n"
        "Standard tier accounts are limited to 100 requests per minute per IP address.\n"
        "## Handling 429 Errors\n"
        "When rate limit is exceeded, the server returns HTTP `429 Too Many Requests` "
        "along with a `Retry-After` header specifying wait seconds.\n"
        "## Batch Operations\n"
        "To avoid throttling during bulk data extraction, use the "
        "`/api/v2/items/batch` endpoint supporting up to 500 records per call."
    ),
    "webhooks.md": (
        "# Webhooks Integration\n"
        "Webhooks deliver real-time event payloads via HTTP POST to your registered callback URL.\n"
        "## Signature Verification\n"
        "Each webhook request includes an `X-Hub-Signature-256` header computed using "
        "HMAC-SHA256 with your webhook secret."
    ),
}

SAMPLE_QUERIES = [
    {"query": "Як оновити прострочений токен доступу?", "expected_ids": ["auth_api.md::sec_1"]},
    {"query": "Що робити при перевищенні ліміту запитів 429?", "expected_ids": ["rate_limits.md::sec_1"]},
    {"query": "Як перевірити справжність вхідного вебхука?", "expected_ids": ["webhooks.md::sec_1"]},
    {"query": "Яка різниця між помилками 401 та 403?", "expected_ids": ["auth_api.md::sec_2"]},
    {"query": "Як завантажити великий масив даних без блокування швидкості?", "expected_ids": ["rate_limits.md::sec_2"]},
    {"query": "Який заголовок використовується для передачі Bearer токена?", "expected_ids": ["auth_api.md::sec_0"]},
]


def _write_sample_queries(path: Path) -> list[dict[str, Any]]:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(SAMPLE_QUERIES, ensure_ascii=False, indent=2), encoding="utf-8")
    return SAMPLE_QUERIES


def bootstrap_sample_docs() -> bool:
    """Create a small demo corpus if no usable Markdown or text documents exist."""
    if load_documents(settings.raw_data_dir):
        return False

    settings.raw_data_dir.mkdir(parents=True, exist_ok=True)
    for filename, text in SAMPLE_DOCUMENTS.items():
        path = settings.raw_data_dir / filename
        if not path.exists() or not path.read_text(encoding="utf-8-sig").strip():
            path.write_text(text, encoding="utf-8")
    return True


def _load_queries(use_sample_defaults: bool) -> list[dict[str, Any]]:
    path = settings.test_queries_path
    if not path.exists():
        if use_sample_defaults:
            return _write_sample_queries(path)
        raise FileNotFoundError(f"Test query file not found: {path}")

    queries = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(queries, list):
        raise ValueError(f"Test query file must contain a JSON array: {path}")
    if not queries and use_sample_defaults:
        return _write_sample_queries(path)
    if not queries:
        raise ValueError(f"No test queries found in {path}")

    for index, item in enumerate(queries):
        if not isinstance(item, dict) or not isinstance(item.get("query"), str):
            raise ValueError(f"Test query at index {index} must be an object with a string 'query'.")
        relevant = item.get("expected_ids", item.get("relevant_sources"))
        if not isinstance(relevant, list) or not all(isinstance(value, str) for value in relevant):
            raise ValueError(
                f"Test query at index {index} must include a string array "
                "'expected_ids' or 'relevant_sources'."
            )
    return queries


def _relevance_targets(
    results: list[dict[str, Any]], item: dict[str, Any]
) -> tuple[list[str], list[str]]:
    if "expected_ids" in item:
        return [result["id"] for result in results], item["expected_ids"]

    retrieved_sources = []
    for result in results:
        metadata = result.get("metadata") or {}
        source = metadata.get("source") or metadata.get("doc_name")
        if source and source not in retrieved_sources:
            retrieved_sources.append(source)
    return retrieved_sources, item["relevant_sources"]


def _average(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def run_experiment() -> None:
    generated_samples = bootstrap_sample_docs()
    documents = load_documents(settings.raw_data_dir)
    if not documents:
        raise ValueError(f"No .md or .txt documents found in {settings.raw_data_dir}")
    queries = _load_queries(generated_samples)

    chunks = []
    for document in documents:
        for index, chunk in enumerate(
            DocumentChunker.markdown_structural_chunking(document.text)
        ):
            chunks.append(
                {
                    "id": f"{document.source}::sec_{index}",
                    "doc_name": document.source,
                    "section": chunk["section"],
                    "content": chunk["content"],
                    "metadata": {"source": document.source},
                }
            )
    if not chunks:
        raise ValueError("No chunks were produced from the documentation corpus.")

    embedder = Embedder(settings.embedding_model)
    store = VectorStore(embedder, str(settings.chroma_dir), "experiment_structural")
    store.clear()
    store.add_chunks(chunks)
    retriever = HybridRetriever(store, chunks)

    top_k = 3
    reports = []
    for mode in ("Vector Search", "Hybrid Search"):
        query_metrics = []
        for item in queries:
            started = time.perf_counter()
            if mode == "Vector Search":
                results = retriever.search_dense(item["query"], top_k=top_k)
            else:
                results = retriever.search_hybrid(
                    item["query"], top_k=top_k, k_rrf=settings.rrf_k
                )
            latency_seconds = time.perf_counter() - started
            retrieved, relevant = _relevance_targets(results, item)
            query_metrics.append(
                evaluate_retrieval(retrieved, relevant, top_k, latency_seconds)
            )

        reports.append(
            {
                "mode": mode,
                f"precision@{top_k}": _average(
                    [metrics[f"precision@{top_k}"] for metrics in query_metrics]
                ),
                f"recall@{top_k}": _average(
                    [metrics[f"recall@{top_k}"] for metrics in query_metrics]
                ),
                "mrr": _average([metrics["mrr"] for metrics in query_metrics]),
                "latency_ms": _average(
                    [metrics["latency_ms"] for metrics in query_metrics]
                ),
            }
        )

    print(
        f"| Retrieval mode | Precision@{top_k} | Recall@{top_k} | MRR | Avg latency (ms) |"
    )
    print("|---|---:|---:|---:|---:|")
    for report in reports:
        print(
            f"| {report['mode']} "
            f"| {report[f'precision@{top_k}']:.4f} "
            f"| {report[f'recall@{top_k}']:.4f} "
            f"| {report['mrr']:.4f} "
            f"| {report['latency_ms']:.2f} |"
        )


if __name__ == "__main__":
    run_experiment()
