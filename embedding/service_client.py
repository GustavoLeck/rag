"""Provedor "service": cliente do serviço HTTP da pasta embedding/service (voyage-4-nano na CPU)."""

from __future__ import annotations

from .base import EmbeddingClient, Kind
from .config import get_embedding_settings


class ServiceEmbedder(EmbeddingClient):
    """Chama o serviço embedding/service: POST /embed e GET /health."""

    def __init__(self, base_url: str | None = None, **kwargs) -> None:
        super().__init__(base_url or get_embedding_settings().embedding_service_url, **kwargs)

    def info(self) -> dict:
        data = self._request("GET", "/health").json()
        self._model = data.get("modelo")
        return data

    def _embed_batch(self, batch: list[str], kind: Kind) -> list[list[float]]:
        payload = {"textos": batch, "tipo": kind, "dimensao": self.dimension}
        data = self._request("POST", "/embed", json=payload).json()
        self._model = data.get("modelo", self._model)
        return data["embeddings"]
