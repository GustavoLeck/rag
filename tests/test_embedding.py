"""Testes do módulo embedding (clientes Ollama e serviço HTTP) com servidores falsos."""

import json
import unicodedata

import httpx
import pytest

from embedding import (
    EmbeddingServiceError,
    OllamaEmbedder,
    ServiceEmbedder,
    make_embedder,
)

MODEL = "hf.co/MongoDB/voyage-4-nano-GGUF:Q8_0"


def _attach(embedder, handler):
    embedder._http = httpx.Client(base_url=embedder.base_url, transport=httpx.MockTransport(handler))
    return embedder


def test_ollama_embedder_adds_prompts_dimensions_and_nfc():
    requests = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        requests.append(body)
        return httpx.Response(200, json={"model": MODEL, "embeddings": [[0.1] * 1024 for _ in body["input"]]})

    embedder = _attach(OllamaEmbedder(base_url="http://ollama:11434"), handler)
    decomposed = unicodedata.normalize("NFD", "configuração")
    docs = embedder.embed_documents(["texto um", decomposed])
    query = embedder.embed_query("como emitir nota?")

    assert len(docs) == 2 and len(query) == 1024
    doc_req, query_req = requests
    assert doc_req["model"] == MODEL
    assert doc_req["dimensions"] == 1024
    assert doc_req["options"]["num_ctx"] == 8192
    assert doc_req["input"][0] == "Represent the document for retrieval: texto um"
    assert doc_req["input"][1].endswith(unicodedata.normalize("NFC", "configuração"))
    assert query_req["input"] == ["Represent the query for retrieving supporting documents: como emitir nota?"]
    assert embedder.model == MODEL


def test_ollama_embedder_batches_requests():
    sizes = []

    def handler(request):
        body = json.loads(request.content)
        sizes.append(len(body["input"]))
        return httpx.Response(200, json={"embeddings": [[0.0] * 1024 for _ in body["input"]]})

    embedder = _attach(OllamaEmbedder(base_url="http://ollama:11434", batch_size=2), handler)
    assert len(embedder.embed_documents(["a", "b", "c", "d", "e"])) == 5
    assert sizes == [2, 2, 1]


def test_ollama_embedder_missing_model():
    def handler(request):
        if request.url.path == "/api/tags":
            return httpx.Response(200, json={"models": [{"name": "qwen3:8b", "model": "qwen3:8b"}]})
        return httpx.Response(404, json={"error": "model not found"})

    embedder = _attach(OllamaEmbedder(base_url="http://ollama:11434"), handler)
    with pytest.raises(EmbeddingServiceError, match="ollama pull"):
        embedder.info()
    with pytest.raises(EmbeddingServiceError, match="ollama pull"):
        embedder.embed_query("oi")


def test_wrong_dimension_is_rejected():
    def handler(request):
        return httpx.Response(200, json={"embeddings": [[0.0] * 2048]})

    embedder = _attach(OllamaEmbedder(base_url="http://ollama:11434"), handler)
    with pytest.raises(EmbeddingServiceError, match="tamanho inesperado"):
        embedder.embed_query("oi")


def test_service_embedder():
    def handler(request):
        body = json.loads(request.content)
        assert body["tipo"] == "query" and body["dimensao"] == 1024
        return httpx.Response(200, json={"embeddings": [[0.2] * 1024], "modelo": "voyageai/voyage-4-nano"})

    embedder = _attach(ServiceEmbedder(base_url="http://embedding:8000"), handler)
    assert len(embedder.embed_query("oi")) == 1024
    assert embedder.model == "voyageai/voyage-4-nano"


def test_factory_follows_setting(monkeypatch):
    from embedding import get_embedding_settings

    monkeypatch.setattr(get_embedding_settings(), "embedding_provider", "service")
    assert isinstance(make_embedder(), ServiceEmbedder)
    monkeypatch.setattr(get_embedding_settings(), "embedding_provider", "ollama")
    assert isinstance(make_embedder(), OllamaEmbedder)
