"""
VeriSight Configuration Module.

Manages settings, API keys, and application-level configuration
loaded from environment variables and .env file.
"""

from __future__ import annotations

import os
from pathlib import Path
from functools import lru_cache

from dotenv import load_dotenv
from pydantic import BaseModel, Field

# Load .env from project root
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(_PROJECT_ROOT / ".env")


class LLMConfig(BaseModel):
    """LLM provider configuration (Claude-only)."""

    api_key: str = Field(default_factory=lambda: os.getenv("ANTHROPIC_API_KEY", ""))
    model: str = Field(
        default_factory=lambda: os.getenv("ANTHROPIC_MODEL", "claude-sonnet-4-20250514")
    )
    timeout: int = Field(
        default_factory=lambda: int(os.getenv("LLM_TIMEOUT", "30"))
    )
    max_retries: int = 3


class RAGConfig(BaseModel):
    """RAG / ChromaDB configuration."""

    persist_dir: str = Field(
        default_factory=lambda: os.getenv("CHROMA_PERSIST_DIR", "./chroma_db")
    )
    embedding_model: str = Field(
        default_factory=lambda: os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")
    )
    top_k: int = 3
    similarity_threshold: float = 0.5


class XTracerConfig(BaseModel):
    """x-tracer integration configuration (post-MVP)."""

    path: str = Field(
        default_factory=lambda: os.getenv("XTRACER_PATH", "./x-tracer")
    )
    enabled: bool = False  # Deferred to post-MVP
    timeout: int = 30


class AppConfig(BaseModel):
    """Top-level application configuration."""

    llm: LLMConfig = Field(default_factory=LLMConfig)
    rag: RAGConfig = Field(default_factory=RAGConfig)
    xtracer: XTracerConfig = Field(default_factory=XTracerConfig)
    output_dir: str = Field(
        default_factory=lambda: os.getenv("OUTPUT_DIR", "./output")
    )
    log_level: str = Field(
        default_factory=lambda: os.getenv("LOG_LEVEL", "INFO")
    )

    def ensure_output_dir(self) -> Path:
        """Create and return the output directory path."""
        path = Path(self.output_dir)
        path.mkdir(parents=True, exist_ok=True)
        return path


@lru_cache(maxsize=1)
def get_config() -> AppConfig:
    """Return a cached singleton AppConfig instance."""
    return AppConfig()
