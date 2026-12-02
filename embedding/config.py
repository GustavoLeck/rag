"""Configuração do módulo de embedding (variáveis de ambiente / arquivo .env)."""

from __future__ import annotations

from functools import lru_cache
from typing import Literal

from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class EmbeddingSettings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # ollama  -> voyage-4-nano (GGUF) servido pelo Ollama, na GPU
    # service -> serviço HTTP da pasta embedding/service, na CPU
    embedding_provider: Literal["ollama", "service"] = "ollama"
    embedding_dim: int = 1024  # 256, 512 ou 1024
    embedding_batch_size: int = 32
    embedding_timeout: float = 600.0

    # Provedor "service"
    embedding_service_url: str = "http://localhost:8001"

    # Provedor "ollama"
    ollama_url: str = "http://localhost:11434"
    ollama_keep_alive: str = "30m"
    ollama_embedding_model: str = "hf.co/MongoDB/voyage-4-nano-GGUF:Q8_0"
    ollama_embedding_num_ctx: int = 8192  # o padrão do modelo (32k) reservaria ~6 GB de GPU
    ollama_embedding_num_gpu: int | None = None  # 0 = roda na CPU e deixa a GPU para o LLM
    ollama_embedding_query_prefix: str = "Represent the query for retrieving supporting documents: "
    ollama_embedding_document_prefix: str = "Represent the document for retrieval: "

    @field_validator("embedding_dim")
    @classmethod
    def _valid_dim(cls, value: int) -> int:
        # O modelo suporta também 2048, mas o índice HNSW do pgvector aceita no máximo 2000 dimensões.
        if value not in (256, 512, 1024):
            raise ValueError("EMBEDDING_DIM deve ser 256, 512 ou 1024")
        return value

    @field_validator("ollama_embedding_num_gpu", mode="before")
    @classmethod
    def _blank_num_gpu(cls, value):
        return None if value in ("", None) else value


@lru_cache
def get_embedding_settings() -> EmbeddingSettings:
    return EmbeddingSettings()
