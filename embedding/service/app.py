"""Serviço de embedding (provedor "service"): modelo aberto voyage-4-nano (Voyage AI / MongoDB) na CPU.

Parte do módulo embedding/. Roda o modelo localmente e expõe uma API HTTP simples, usada
pelo cliente embedding/service_client.py (ingestão e agente) quando EMBEDDING_PROVIDER=service:

    POST /embed   {"textos": [...], "tipo": "document" | "query", "dimensao": 1024}
    GET  /health

O modelo gera vetores de 2048 dimensões treinados com Matryoshka (MRL): cortamos
para a dimensão pedida (256, 512, 1024 ou 2048) e renormalizamos (norma L2 = 1).
Documentos e consultas usam prompts diferentes, definidos no próprio modelo
(encode_document / encode_query do sentence-transformers).
"""

from __future__ import annotations

import logging
import os
import threading
import time
from contextlib import asynccontextmanager
from typing import Literal

import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

MODEL_ID = os.getenv("MODEL_ID", "voyageai/voyage-4-nano")
MODEL_REVISION = os.getenv("MODEL_REVISION") or None  # fixe um commit do Hugging Face em produção
DEVICE = os.getenv("DEVICE", "cpu")
MAX_SEQ_LENGTH = int(os.getenv("MAX_SEQ_LENGTH", "2048"))  # tokens por texto (o modelo aceita até 32k)
BATCH_SIZE = int(os.getenv("BATCH_SIZE", "16"))
MAX_TEXTS_PER_REQUEST = int(os.getenv("MAX_TEXTS_PER_REQUEST", "256"))
TORCH_THREADS = os.getenv("TORCH_THREADS")
ALLOWED_DIMS = (256, 512, 1024, 2048)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
for _noisy in ("httpx", "httpx2", "httpcore", "huggingface_hub"):
    logging.getLogger(_noisy).setLevel(logging.WARNING)
log = logging.getLogger("embedding.service")

_state: dict = {}
_lock = threading.Lock()  # o modelo processa um lote por vez; o torch já paraleliza internamente


@asynccontextmanager
async def lifespan(_: FastAPI):
    import torch
    from sentence_transformers import SentenceTransformer

    if TORCH_THREADS:
        torch.set_num_threads(int(TORCH_THREADS))
    log.info("Carregando %s (revisão %s) em %s...", MODEL_ID, MODEL_REVISION or "mais recente", DEVICE)
    started = time.perf_counter()
    model = SentenceTransformer(
        MODEL_ID,
        revision=MODEL_REVISION,
        trust_remote_code=True,  # exigido pelo modelo (arquitetura Qwen3 bidirecional)
        device=DEVICE,
    )
    model.max_seq_length = MAX_SEQ_LENGTH
    _state["model"] = model
    _state["full_dim"] = model.get_sentence_embedding_dimension()
    log.info(
        "Modelo pronto em %.1fs (dimensão nativa %s, max_seq_length %s)",
        time.perf_counter() - started,
        _state["full_dim"],
        MAX_SEQ_LENGTH,
    )
    yield
    _state.clear()


app = FastAPI(title="ragdocs-embedding-service", version="0.1.0", lifespan=lifespan)


class EmbedRequest(BaseModel):
    textos: list[str] = Field(min_length=1, description="Textos a vetorizar.")
    tipo: Literal["document", "query"] = Field(
        "document", description="'document' para trechos indexados, 'query' para perguntas."
    )
    dimensao: int = Field(1024, description="Dimensão de saída: 256, 512, 1024 ou 2048.")


class EmbedResponse(BaseModel):
    embeddings: list[list[float]]
    modelo: str
    dimensao: int
    tipo: str


@app.get("/health")
def health() -> dict:
    if "model" not in _state:
        raise HTTPException(status_code=503, detail="Modelo carregando.")
    return {
        "status": "ok",
        "modelo": MODEL_ID,
        "revisao": MODEL_REVISION,
        "dimensao_nativa": _state["full_dim"],
        "dimensoes_suportadas": ALLOWED_DIMS,
        "max_seq_length": MAX_SEQ_LENGTH,
        "device": DEVICE,
    }


@app.post("/embed", response_model=EmbedResponse)
def embed(req: EmbedRequest) -> EmbedResponse:
    model = _state.get("model")
    if model is None:
        raise HTTPException(status_code=503, detail="Modelo carregando.")
    if req.dimensao not in ALLOWED_DIMS:
        raise HTTPException(status_code=422, detail=f"dimensao deve ser uma de {ALLOWED_DIMS}.")
    if len(req.textos) > MAX_TEXTS_PER_REQUEST:
        raise HTTPException(
            status_code=413, detail=f"Máximo de {MAX_TEXTS_PER_REQUEST} textos por requisição."
        )

    encode = model.encode_document if req.tipo == "document" else model.encode_query
    textos = [t if t.strip() else " " for t in req.textos]
    started = time.perf_counter()
    with _lock:
        vectors = encode(
            textos,
            batch_size=BATCH_SIZE,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
    vectors = np.asarray(vectors, dtype=np.float32)[:, : req.dimensao]
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    vectors = vectors / norms
    log.info(
        "%d %s(s) vetorizados em %.2fs (dim %d)",
        len(textos),
        req.tipo,
        time.perf_counter() - started,
        req.dimensao,
    )
    return EmbedResponse(
        embeddings=vectors.tolist(), modelo=MODEL_ID, dimensao=req.dimensao, tipo=req.tipo
    )
