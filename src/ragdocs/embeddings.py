"""Clientes de embedding. O provedor é escolhido por EMBEDDING_PROVIDER:

- ollama -> voyage-4-nano (GGUF) servido pelo Ollama, na GPU (padrão)
- voyage -> serviço da pasta voyage/ (voyage-4-nano com sentence-transformers, na CPU)

Os dois usam o mesmo modelo e geram vetores equivalentes; mesmo assim, ao trocar
de provedor rode `ragdocs reembed` para recalcular os vetores gravados.
"""

from __future__ import annotations

import logging
import time
import unicodedata
from collections.abc import Sequence
from typing import Literal

import httpx

from .config import get_settings

log = logging.getLogger(__name__)

_RETRY_STATUS = {429, 500, 502, 503, 504}

Kind = Literal["document", "query"]


class EmbeddingServiceError(RuntimeError):
    """O serviço de embedding não respondeu como esperado."""


class EmbeddingClient:
    """Base: lotes, validação do tamanho dos vetores e novas tentativas com espera."""

    def __init__(
        self,
        base_url: str,
        dimension: int | None = None,
        batch_size: int | None = None,
        timeout: float | None = None,
        max_attempts: int = 5,
    ) -> None:
        settings = get_settings()
        self.base_url = base_url.rstrip("/")
        self.dimension = dimension or settings.embedding_dim
        self.batch_size = batch_size or settings.embedding_batch_size
        self.max_attempts = max_attempts
        self._http = httpx.Client(base_url=self.base_url, timeout=timeout or settings.embedding_timeout)
        self._model: str | None = None

    def close(self) -> None:
        self._http.close()

    def info(self) -> dict:
        """Estado do provedor; deve conter a chave 'modelo'."""
        raise NotImplementedError

    @property
    def model(self) -> str:
        if self._model is None:
            self.info()
        return self._model or "desconhecido"

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return self._embed(texts, "document")

    def embed_query(self, text: str) -> list[float]:
        return self._embed([text], "query")[0]

    def _embed(self, texts: Sequence[str], kind: Kind) -> list[list[float]]:
        vectors: list[list[float]] = []
        for start in range(0, len(texts), self.batch_size):
            batch = list(texts[start : start + self.batch_size])
            embeddings = self._embed_batch(batch, kind)
            if len(embeddings) != len(batch) or any(len(v) != self.dimension for v in embeddings):
                raise EmbeddingServiceError("Resposta do serviço de embedding com tamanho inesperado.")
            vectors.extend(embeddings)
        return vectors

    def _embed_batch(self, batch: list[str], kind: Kind) -> list[list[float]]:
        raise NotImplementedError

    def _describe_error(self, response: httpx.Response) -> str:
        return f"Serviço de embedding respondeu {response.status_code}: {response.text[:300]}"

    def _request(self, method: str, path: str, **kwargs) -> httpx.Response:
        delay = 2.0
        for attempt in range(1, self.max_attempts + 1):
            try:
                response = self._http.request(method, path, **kwargs)
            except httpx.TransportError as exc:
                error: str = f"{exc.__class__.__name__}: {exc}"
            else:
                if response.status_code < 400:
                    return response
                if response.status_code not in _RETRY_STATUS:
                    raise EmbeddingServiceError(self._describe_error(response))
                error = f"HTTP {response.status_code}"
            if attempt == self.max_attempts:
                raise EmbeddingServiceError(f"Serviço de embedding indisponível em {self.base_url} ({error}).")
            log.warning("Embedding: %s; nova tentativa em %.0fs (%d/%d).", error, delay, attempt, self.max_attempts)
            time.sleep(delay)
            delay = min(delay * 2, 30.0)
        raise AssertionError("unreachable")


class VoyageServiceEmbedder(EmbeddingClient):
    """Serviço HTTP da pasta voyage/ (POST /embed, GET /health)."""

    def __init__(self, base_url: str | None = None, **kwargs) -> None:
        super().__init__(base_url or get_settings().embeddings_url, **kwargs)

    def info(self) -> dict:
        data = self._request("GET", "/health").json()
        self._model = data.get("modelo")
        return data

    def _embed_batch(self, batch: list[str], kind: Kind) -> list[list[float]]:
        payload = {"textos": batch, "tipo": kind, "dimensao": self.dimension}
        data = self._request("POST", "/embed", json=payload).json()
        self._model = data.get("modelo", self._model)
        return data["embeddings"]


def _with_space(prefix: str) -> str:
    return prefix if not prefix or prefix.endswith((" ", "\n")) else prefix + " "


class OllamaEmbedder(EmbeddingClient):
    """Modelo de embedding servido pelo Ollama (POST /api/embed).

    O Ollama não aplica os prompts do modelo: os prefixos de consulta/documento
    (do voyage-4-nano, por padrão) são adicionados aqui. Os textos são normalizados
    em Unicode NFC, como pede o card do modelo.
    """

    def __init__(self, base_url: str | None = None, model: str | None = None, **kwargs) -> None:
        settings = get_settings()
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


def make_embedder(**kwargs) -> EmbeddingClient:
    """Cria o cliente do provedor configurado em EMBEDDING_PROVIDER."""
    if get_settings().embedding_provider == "voyage":
        return VoyageServiceEmbedder(**kwargs)
    return OllamaEmbedder(**kwargs)
