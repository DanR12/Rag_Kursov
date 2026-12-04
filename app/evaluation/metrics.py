"""Standard information retrieval metrics."""

from collections.abc import Iterable, Sequence


def precision_at_k(retrieved: Sequence[str], relevant: Iterable[str], k: int) -> float:
    if k <= 0:
        raise ValueError("k must be positive")
    relevant_set = set(relevant)
    return sum(item in relevant_set for item in retrieved[:k]) / k


def recall_at_k(retrieved: Sequence[str], relevant: Iterable[str], k: int) -> float:
    relevant_set = set(relevant)
    if k <= 0:
        raise ValueError("k must be positive")
    return sum(item in relevant_set for item in retrieved[:k]) / len(relevant_set) if relevant_set else 0.0


def reciprocal_rank(retrieved: Sequence[str], relevant: Iterable[str]) -> float:
    relevant_set = set(relevant)
    return next((1.0 / rank for rank, item in enumerate(retrieved, start=1) if item in relevant_set), 0.0)


def average_latency_ms(latencies_seconds: Sequence[float]) -> float:
    return sum(latencies_seconds) * 1000 / len(latencies_seconds) if latencies_seconds else 0.0


def evaluate_retrieval(retrieved: Sequence[str], relevant: Iterable[str], k: int, latency_seconds: float = 0.0) -> dict[str, float]:
    relevant_set = set(relevant)
    return {
        f"precision@{k}": precision_at_k(retrieved, relevant_set, k),
        f"recall@{k}": recall_at_k(retrieved, relevant_set, k),
        "mrr": reciprocal_rank(retrieved, relevant_set),
        "latency_ms": latency_seconds * 1000,
    }


class RetrievalMetrics:
    """Class-based API for the retrieval metric helpers."""

    precision_at_k = staticmethod(precision_at_k)
    recall_at_k = staticmethod(recall_at_k)
    reciprocal_rank = staticmethod(reciprocal_rank)