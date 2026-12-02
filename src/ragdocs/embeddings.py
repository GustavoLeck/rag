"""Cliente HTTP do serviço de embedding (pasta voyage/, modelo voyage-4-nano)."""

from __future__ import annotations

import logging
import time
from collections.abc import Sequence
from typing import Literal

import httpx

from .config import get_settings

log = logging.getLogger(__name__)

_RETRY_STATUS = {429, 500, 502, 503, 504}


class EmbeddingServiceError(RuntimeError):
    """O serviço de embedding não respondeu como esperado."""


class EmbeddingClient:
    def __init__(
        self,
        base_url: str | None = None,
        dimension: int | None = None,
        batch_size: int | None = None,
        timeout: float | None = None,
        max_attempts: int = 5,
    ) -> None:
        settings = get_settings()
        self.base_url = (base_url or settings.embeddings_url).rstrip("/")
        self.dimension = dimension or settings.embedding_dim
        self.batch_size = batch_size or settings.embedding_batch_size
        self.max_attempts = max_attempts
        self._http = httpx.Client(base_url=self.base_url, timeout=timeout or settings.embedding_timeout)
        self._model: str | None = None

    def close(self) -> None:
        self._http.close()

    def info(self) -> dict:
        """Dados do /health do serviço (modelo, dimensões suportadas...)."""
        response = self._request("GET", "/health")
        data = response.json()
        self._model = data.get("modelo")
        return data

    @property
    def model(self) -> str:
        if self._model is None:
            self.info()
        return self._model or "desconhecido"

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return self._embed(texts, "document")

    def embed_query(self, text: str) -> list[float]:
        return self._embed([text], "query")[0]

    def _embed(self, texts: Sequence[str], kind: Literal["document", "query"]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for start in range(0, len(texts), self.batch_size):
            batch = list(texts[start : start + self.batch_size])
            payload = {"textos": batch, "tipo": kind, "dimensao": self.dimension}
            data = self._request("POST", "/embed", json=payload).json()
            embeddings = data["embeddings"]
            if len(embeddings) != len(batch) or any(len(v) != self.dimension for v in embeddings):
                raise EmbeddingServiceError("Resposta do serviço de embedding com tamanho inesperado.")
            self._model = data.get("modelo", self._model)
            vectors.extend(embeddings)
        return vectors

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
                    raise EmbeddingServiceError(
                        f"Serviço de embedding respondeu {response.status_code}: {response.text[:300]}"
                    )
                error = f"HTTP {response.status_code}"
            if attempt == self.max_attempts:
                raise EmbeddingServiceError(
                    f"Serviço de embedding indisponível em {self.base_url} ({error})."
                )
            log.warning("Embedding: %s; nova tentativa em %.0fs (%d/%d).", error, delay, attempt, self.max_attempts)
            time.sleep(delay)
            delay = min(delay * 2, 30.0)
        raise AssertionError("unreachable")
