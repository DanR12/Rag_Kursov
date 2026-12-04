"""Reciprocal Rank Fusion for dense and sparse result lists."""

from typing import Any

from rank_bm25 import BM25Okapi


def reciprocal_rank_fusion(
    result_lists: list[list[dict[str, Any]]], top_k: int = 5, rrf_k: int = 60
) -> list[dict[str, Any]]:
    fused: dict[str, dict[str, Any]] = {}
    for results in result_lists:
        for rank, result in enumerate(results, start=1):
            chunk_id = result["id"]
            if chunk_id not in fused:
                fused[chunk_id] = {**result, "score": 0.0}
            fused[chunk_id]["score"] += 1.0 / (rrf_k + rank)
    return sorted(fused.values(), key=lambda item: item["score"], reverse=True)[:top_k]


def hybrid_search(dense_results: list[dict[str, Any]], sparse_results: list[dict[str, Any]], top_k: int = 5, rrf_k: int = 60) -> list[dict[str, Any]]:
    return reciprocal_rank_fusion([dense_results, sparse_results], top_k=top_k, rrf_k=rrf_k)


class HybridRetriever:
    """Combine the project's vector search and a BM25 index with RRF."""

    def __init__(self, vector_store: Any, chunk_records: list[dict[str, Any]]) -> None:
        self.vector_store = vector_store
        self.chunk_records = chunk_records
        self.bm25 = (
            BM25Okapi([record["content"].lower().split() for record in chunk_records])
            if chunk_records
            else None
        )

    def search_dense(self, query: str, top_k: int = 10) -> list[dict[str, Any]]:
        if top_k <= 0:
            return []
        if hasattr(self.vector_store, "query"):
            return self.vector_store.query(query_text=query, n_results=top_k)
        results = self.vector_store.search(query, top_k)
        return [{**result, "content": result["content"] if "content" in result else result["text"]} for result in results]

    def search_sparse(self, query: str, top_k: int = 10) -> list[dict[str, Any]]:
        if self.bm25 is None or top_k <= 0:
            return []
        scores = self.bm25.get_scores(query.lower().split())
        indices = sorted(range(len(scores)), key=lambda index: (-scores[index], index))[:top_k]
        results = []
        for index in indices:
            record = self.chunk_records[index]
            metadata = dict(record.get("metadata", {}))
            if "doc_name" in record:
                metadata["doc_name"] = record["doc_name"]
            if "section" in record:
                metadata["section"] = record["section"]
            elif "section" not in metadata and "heading" not in metadata:
                metadata["section"] = "General"
            results.append({
                "id": record["id"],
                "content": record["content"],
                "metadata": metadata,
                "score": float(scores[index]),
            })
        return results

    def search_hybrid(self, query: str, top_k: int = 5, k_rrf: int = 60) -> list[dict[str, Any]]:
        dense_hits = self.search_dense(query, top_k=top_k * 2)
        sparse_hits = self.search_sparse(query, top_k=top_k * 2)
        return reciprocal_rank_fusion([dense_hits, sparse_hits], top_k=top_k, rrf_k=k_rrf)