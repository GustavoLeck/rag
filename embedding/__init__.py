"""Módulo de embedding do ragdocs: transforma texto em vetores com o modelo voyage-4-nano.

Uso:

    from embedding import make_embedder

    embedder = make_embedder()
    vetores = embedder.embed_documents(["trecho 1", "trecho 2"])  # para indexar
    consulta = embedder.embed_query("como emitir nota?")          # para buscar

Provedores (EMBEDDING_PROVIDER):
- ollama  -> voyage-4-nano (GGUF) servido pelo Ollama, na GPU (padrão)  -> ollama.py
- service -> serviço HTTP da pasta service/, na CPU                     -> service_client.py
"""

from .base import EmbeddingClient, EmbeddingServiceError
from .config import EmbeddingSettings, get_embedding_settings
from .ollama import OllamaEmbedder
from .service_client import ServiceEmbedder


def make_embedder(**kwargs) -> EmbeddingClient:
    """Cria o cliente do provedor configurado em EMBEDDING_PROVIDER."""
    if get_embedding_settings().embedding_provider == "service":
        return ServiceEmbedder(**kwargs)
    return OllamaEmbedder(**kwargs)


__all__ = [
    "EmbeddingClient",
    "EmbeddingServiceError",
    "EmbeddingSettings",
    "OllamaEmbedder",
    "ServiceEmbedder",
    "get_embedding_settings",
    "make_embedder",
]
