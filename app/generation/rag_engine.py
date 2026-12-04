"""RAG prompt construction and OpenAI-compatible chat completion."""

import time
from typing import Any

from openai import OpenAI

from app.config import Settings, settings
from app.retrieval.hybrid import hybrid_search


class RAGEngine:
    def __init__(
        self,
        retriever: Any,
        vector_store: Any | None = None,
        bm25_search: Any | None = None,
    ) -> None:
        self.settings = retriever if isinstance(retriever, Settings) else settings
        if isinstance(retriever, Settings):
            if vector_store is None or bm25_search is None:
                raise ValueError("vector_store and bm25_search are required with Settings.")
            self.retriever = None
            self.vector_store = vector_store
            self.bm25_search = bm25_search
        else:
            self.retriever = retriever
            self.vector_store = None
            self.bm25_search = None

        self.client = None
        if self.settings.llm_api_key:
            client_args: dict[str, Any] = {"api_key": self.settings.llm_api_key}
            if self.settings.llm_base_url:
                client_args["base_url"] = self.settings.llm_base_url
            self.client = OpenAI(**client_args)

    def retrieve(
        self, question: str, mode: str = "hybrid", top_k: int | None = None
    ) -> list[dict[str, Any]]:
        if mode not in {"dense", "sparse", "bm25", "hybrid"}:
            raise ValueError("mode must be one of: dense, sparse, bm25, hybrid")
        result_limit = self.settings.top_k if top_k is None else top_k
        if result_limit <= 0:
            raise ValueError("top_k must be positive")

        if self.retriever is not None:
            if mode == "dense":
                results = self.retriever.search_dense(question, top_k=result_limit)
            elif mode in {"sparse", "bm25"}:
                results = self.retriever.search_sparse(question, top_k=result_limit)
            else:
                results = self.retriever.search_hybrid(
                    question, top_k=result_limit, k_rrf=self.settings.rrf_k
                )
        else:
            dense = self.vector_store.search(question, result_limit)
            if mode == "dense":
                results = dense
            else:
                sparse = self.bm25_search.search(question, result_limit)
                results = sparse if mode in {"sparse", "bm25"} else hybrid_search(
                    dense, sparse, result_limit, self.settings.rrf_k
                )

        return [
            {
                **result,
                "content": result["content"] if "content" in result else result.get("text", ""),
                "metadata": result.get("metadata") or {},
            }
            for result in results
        ]

    @staticmethod
    def _build_prompt(query: str, contexts: list[dict[str, Any]]) -> str:
        context_blocks = []
        for index, context in enumerate(contexts, start=1):
            metadata = context["metadata"]
            source = metadata.get("doc_name", metadata.get("source", "unknown"))
            section = metadata.get("section", metadata.get("heading", "General"))
            context_blocks.append(
                f"[Джерело {index}: {source} | Розділ: {section}]\n{context['content']}"
            )

        formatted_context = "\n\n---\n\n".join(context_blocks)
        return (
            "Ти — технічний інженерний асистент. Відповідай на запитання користувача "
            "ВИКЛЮЧНО на основі наданого нижче контексту.\n"
            "Правила:\n"
            "1. Не вигадуй фактів, ендпоінтів, параметрів чи кодів помилок, яких немає в контексті.\n"
            "2. Якщо відповіді немає у наданих джерелах, чітко напиши: "
            "'У наданій документації відсутня інформація для відповіді на це запитання.'\n"
            "3. У відповіді обов'язково вказуй посилання на джерела у форматі [Джерело X].\n\n"
            f"КОНТЕКСТ:\n{formatted_context}\n\n"
            f"ЗАПИТАННЯ КОРИСТУВАЧА: {query}"
        )

    def answer(
        self, query: str, mode: str = "hybrid", top_k: int | None = None
    ) -> dict[str, Any]:
        if top_k is not None and top_k <= 0:
            raise ValueError("top_k must be positive")

        start_time = time.perf_counter()
        contexts = self.retrieve(query, mode, top_k)
        retrieval_time = time.perf_counter() - start_time

        if not contexts:
            generated_text = (
                "У наданій документації відсутня інформація для відповіді на це запитання."
            )
        elif self.client is None:
            generated_text = (
                "[LLM API_KEY не задано — демонстраційний режим] "
                "Знайдено релевантні фрагменти."
            )
        else:
            response = self.client.chat.completions.create(
                model=self.settings.llm_model,
                messages=[{"role": "user", "content": self._build_prompt(query, contexts)}],
                temperature=0.1,
            )
            generated_text = response.choices[0].message.content or ""

        total_time = time.perf_counter() - start_time
        sources = [
            {
                "id": context["id"],
                "doc_name": context["metadata"].get(
                    "doc_name", context["metadata"].get("source")
                ),
                "section": context["metadata"].get(
                    "section", context["metadata"].get("heading")
                ),
                "score": round(float(context.get("score", 0.0)), 4),
            }
            for context in contexts
        ]
        return {
            "query": query,
            "mode": mode,
            "answer": generated_text,
            "sources": sources,
            "metrics": {
                "retrieval_latency_sec": round(retrieval_time, 4),
                "total_latency_sec": round(total_time, 4),
            },
            "results": contexts,
        }