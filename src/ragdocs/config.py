"""Configuração via variáveis de ambiente / arquivo .env."""

from __future__ import annotations

import re
from functools import lru_cache
from typing import Literal

from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # Banco (Postgres com pgvector)
    database_url: str = "postgresql://localhost:5432/rag"

    # Embedding: ollama (voyage-4-nano GGUF na GPU) ou voyage (serviço da pasta voyage/, na CPU)
    embedding_provider: Literal["ollama", "voyage"] = "ollama"
    embeddings_url: str = "http://localhost:8001"  # serviço voyage/
    ollama_embedding_model: str = "hf.co/MongoDB/voyage-4-nano-GGUF:Q8_0"
    ollama_embedding_num_ctx: int = 8192  # o padrão do modelo (32k) reservaria ~6 GB de GPU
    ollama_embedding_num_gpu: int | None = None  # 0 = roda o embedding na CPU (libera a GPU para o chat)
    ollama_embedding_query_prefix: str = "Represent the query for retrieving supporting documents: "
    ollama_embedding_document_prefix: str = "Represent the document for retrieval: "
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

    # Agente: provedor do LLM que escreve as respostas
    llm_provider: Literal["ollama", "anthropic"] = "ollama"

    # Ollama (modelo local, gratuito)
    ollama_url: str = "http://localhost:11434"
    ollama_model: str = "qwen3:8b"
    ollama_num_ctx: int = 12288  # janela de contexto em tokens (padrão do Ollama é pequeno demais para RAG)
    ollama_think: str = "false"  # true | false | valor do modelo (ex.: low) | vazio = padrão do modelo
    ollama_temperature: float = 0.2
    ollama_keep_alive: str = "30m"  # tempo que o modelo fica carregado na GPU após o uso
    ollama_timeout: float = 600.0
    ollama_max_tool_rounds: int = 2

    # Claude (API paga da Anthropic)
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

    @field_validator("ollama_embedding_num_gpu", mode="before")
    @classmethod
    def _blank_num_gpu(cls, value):
        return None if value in ("", None) else value

    @property
    def ollama_think_value(self) -> bool | str | None:
        """Valor do campo `think` da API do Ollama (None = não enviar, usa o padrão do modelo)."""
        value = self.ollama_think.strip().lower()
        if not value:
            return None
        if value in ("true", "1", "yes", "sim"):
            return True
        if value in ("false", "0", "no", "nao", "não"):
            return False
        return value


@lru_cache
def get_settings() -> Settings:
    return Settings()
