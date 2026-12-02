"""Configuração via variáveis de ambiente / arquivo .env."""

from __future__ import annotations

import re
from functools import lru_cache

from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # Banco (Postgres com pgvector)
    database_url: str = "postgresql://localhost:5432/rag"

    # Serviço de embedding (pasta voyage/, modelo voyage-4-nano)
    embeddings_url: str = "http://localhost:8001"
    embedding_dim: int = 1024  # 256, 512 ou 1024
    embedding_batch_size: int = 32
    embedding_timeout: float = 600.0

    # Chunking
    chunk_size: int = 1500  # caracteres
    chunk_overlap: int = 200

    # Busca
    text_search_config: str = "portuguese"  # configuração de full-text do Postgres
    search_candidates: int = 40  # candidatos por método antes da fusão (RRF)
    search_top_k: int = 6

    # Agente (Claude)
    claude_model: str = "claude-opus-5-5"
    claude_effort: str = "medium"  # low | medium | high | xhigh | max
    claude_max_tokens: int = 16000
    agent_max_tool_rounds: int = 5

    # API HTTP
    api_key: str | None = None  # se definida, exige o header X-API-Key
    upload_max_mb: int = 50
    default_collection: str = "default"

    @field_validator("text_search_config")
    @classmethod
    def _valid_ts_config(cls, value: str) -> str:
        if not re.fullmatch(r"[a-z_]+", value):
            raise ValueError("TEXT_SEARCH_CONFIG deve ser um nome simples, ex.: portuguese, english, simple")
        return value

    @field_validator("embedding_dim")
    @classmethod
    def _valid_dim(cls, value: int) -> int:
        # O modelo suporta também 2048, mas o índice HNSW do pgvector aceita no máximo 2000 dimensões.
        if value not in (256, 512, 1024):
            raise ValueError("EMBEDDING_DIM deve ser 256, 512 ou 1024")
        return value

    @field_validator("api_key")
    @classmethod
    def _empty_is_none(cls, value: str | None) -> str | None:
        return value or None


@lru_cache
def get_settings() -> Settings:
    return Settings()
