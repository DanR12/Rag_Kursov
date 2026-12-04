"""Project paths and runtime settings."""

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

ROOT_DIR = Path(__file__).resolve().parent.parent
load_dotenv(ROOT_DIR / ".env")


def _project_path(environment_variable: str, default: str) -> Path:
    path = Path(os.getenv(environment_variable, default)).expanduser()
    return path if path.is_absolute() else ROOT_DIR / path


@dataclass(frozen=True)
class Settings:
    raw_data_dir: Path = _project_path("RAW_DATA_DIR", "./data/raw")
    test_queries_path: Path = _project_path("TEST_QUERIES_PATH", "./data/test_queries.json")
    chroma_dir: Path = _project_path("CHROMA_DB_PATH", "./data/chroma_db")
    embedding_model: str = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
    llm_model: str = os.getenv("LLM_MODEL", "gpt-4o-mini")
    llm_base_url: str | None = os.getenv("LLM_BASE_URL")
    llm_api_key: str | None = os.getenv("LLM_API_KEY") or os.getenv("OPENAI_API_KEY")
    collection_name: str = os.getenv("CHROMA_COLLECTION", "technical_docs")
    chunk_size: int = int(os.getenv("CHUNK_SIZE", "1000"))
    chunk_overlap: int = int(os.getenv("CHUNK_OVERLAP", "150"))
    top_k: int = int(os.getenv("TOP_K", "5"))
    rrf_k: int = int(os.getenv("RRF_K", "60"))


settings = Settings()


class Config:
    """Uppercase compatibility settings for callers using the legacy config API."""

    LLM_API_KEY = settings.llm_api_key or ""
    LLM_BASE_URL = settings.llm_base_url or "https://api.openai.com/v1"
    LLM_MODEL = settings.llm_model
    EMBEDDING_MODEL = settings.embedding_model
    CHROMA_DB_PATH = str(settings.chroma_dir)
    RAW_DATA_DIR = str(settings.raw_data_dir)
    TEST_QUERIES_PATH = str(settings.test_queries_path)