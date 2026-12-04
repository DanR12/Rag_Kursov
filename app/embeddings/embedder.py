"""Sentence-transformers embedding backend."""

from sentence_transformers import SentenceTransformer


class Embedder:
    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2") -> None:
        self.model = SentenceTransformer(model_name)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        vectors = self.model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
        return vectors.tolist()

    def embed_query(self, text: str) -> list[float]:
        return self.embed_documents([text])[0]

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        return self.embed_documents(texts)


class LocalEmbedder(Embedder):
    """Compatibility name for the local sentence-transformers embedder."""