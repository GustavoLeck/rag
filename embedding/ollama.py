"""Provedor "ollama": voyage-4-nano (GGUF) servido pelo Ollama, normalmente na GPU."""

from __future__ import annotations

import unicodedata

import httpx

from .base import EmbeddingClient, EmbeddingServiceError, Kind
from .config import get_embedding_settings


def _with_space(prefix: str) -> str:
    return prefix if not prefix or prefix.endswith((" ", "\n")) else prefix + " "


class OllamaEmbedder(EmbeddingClient):
    """Chama POST /api/embed do Ollama.

    O Ollama não aplica os prompts do modelo: os prefixos de consulta/documento
    (do voyage-4-nano, por padrão) são adicionados aqui. Os textos são normalizados
    em Unicode NFC, como pede o card do modelo.
    """

    def __init__(self, base_url: str | None = None, model: str | None = None, **kwargs) -> None:
        settings = get_embedding_settings()
        super().__init__(base_url or settings.ollama_url, **kwargs)
        self.model_name = model or settings.ollama_embedding_model
        self.prefixes = {
            "query": _with_space(settings.ollama_embedding_query_prefix),
            "document": _with_space(settings.ollama_embedding_document_prefix),
        }
        self.options = {
            "num_ctx": settings.ollama_embedding_num_ctx,
            "num_batch": settings.ollama_embedding_num_ctx,
        }
        if settings.ollama_embedding_num_gpu is not None:
            self.options["num_gpu"] = settings.ollama_embedding_num_gpu
        self.keep_alive = settings.ollama_keep_alive

    def _describe_error(self, response: httpx.Response) -> str:
        try:
            detail = response.json().get("error", response.text)
        except ValueError:
            detail = response.text[:300]
        if response.status_code == 404:
            return f"Modelo de embedding '{self.model_name}' não encontrado no Ollama. Rode: ollama pull {self.model_name}"
        return f"Ollama respondeu {response.status_code}: {detail}"

    def info(self) -> dict:
        tags = self._request("GET", "/api/tags").json()
        names = {m.get("name") for m in tags.get("models", [])} | {m.get("model") for m in tags.get("models", [])}
        if self.model_name not in names and f"{self.model_name}:latest" not in names:
            raise EmbeddingServiceError(
                f"Modelo de embedding '{self.model_name}' não baixado no Ollama. Rode: ollama pull {self.model_name}"
            )
        self._model = self.model_name
        return {"status": "ok", "modelo": self.model_name, "provedor": "ollama", "url": self.base_url}

    def _embed_batch(self, batch: list[str], kind: Kind) -> list[list[float]]:
        prefix = self.prefixes[kind]
        payload = {
            "model": self.model_name,
            "input": [prefix + unicodedata.normalize("NFC", text) for text in batch],
            "dimensions": self.dimension,
            "truncate": True,
            "keep_alive": self.keep_alive,
            "options": self.options,
        }
        data = self._request("POST", "/api/embed", json=payload).json()
        self._model = self.model_name
        return data["embeddings"]
