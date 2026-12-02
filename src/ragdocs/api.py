"""API HTTP: agente de perguntas (LLM + RAG), busca e gestão de documentos."""

from __future__ import annotations

import json
import logging
import secrets
import shutil
import tempfile
from contextlib import asynccontextmanager
from dataclasses import asdict
from pathlib import Path, PurePath
from typing import Annotated
from uuid import UUID

import anthropic
from fastapi import BackgroundTasks, Depends, FastAPI, File, Form, Header, HTTPException, Query, UploadFile
from pydantic import BaseModel, Field

from embedding import EmbeddingServiceError, make_embedder

from .agent import (
    AgentConfigError,
    BaseAgent,
    ConversationNotFound,
    ConversationProviderMismatch,
    LLMUnavailableError,
    make_agent,
)
from .config import get_settings
from .db import SchemaMismatchError, check_embedding_config, close_pool, connection, init_schema
from .pipeline import delete_document, embed_pending, ingest_file
from .search import hybrid_search

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
for _noisy in ("httpx", "httpcore", "pdfminer"):
    logging.getLogger(_noisy).setLevel(logging.WARNING)
log = logging.getLogger("ragdocs.api")

_state: dict = {}


@asynccontextmanager
async def lifespan(_: FastAPI):
    embedder = make_embedder()
    model = None
    try:
        model = embedder.info().get("modelo")
    except EmbeddingServiceError as exc:
        log.warning("Serviço de embedding indisponível na inicialização: %s", exc)
    try:
        init_schema(model)
    except SchemaMismatchError as exc:
        # A API sobe mesmo assim; o /health avisa até o reembed ser feito.
        log.error("%s", exc)
    _state["embedder"] = embedder
    _state["agent"] = make_agent(embedder)
    log.info("Provedor do agente: %s", _state["agent"].health())
    yield
    embedder.close()
    close_pool()
    _state.clear()


app = FastAPI(
    title="ragdocs — agente especialista na base de conhecimento",
    version="0.1.0",
    description="Perguntas respondidas com a documentação indexada (PostgreSQL + pgvector + voyage-4-nano + Ollama/Claude).",
    lifespan=lifespan,
)


def require_api_key(x_api_key: Annotated[str | None, Header()] = None) -> None:
    expected = get_settings().api_key
    if expected and not (x_api_key and secrets.compare_digest(x_api_key, expected)):
        raise HTTPException(status_code=401, detail="X-API-Key ausente ou inválida.")


Protected = [Depends(require_api_key)]


# ---------------------------------------------------------------------------- modelos
class PerguntaIn(BaseModel):
    pergunta: str = Field(min_length=1, max_length=8000)
    colecao: str | None = Field(None, description="Restringe a busca a uma coleção.")
    conversa_id: UUID | None = Field(None, description="Continua uma conversa anterior.")


class Fonte(BaseModel):
    documento: str
    arquivo: str
    secao: str | None
    trecho: str
    score: float
    similaridade: float | None


class PerguntaOut(BaseModel):
    resposta: str
    conversa_id: str
    fontes: list[Fonte]
    buscas: list[str]
    modelo: str
    stop_reason: str | None
    recusado: bool
    truncado: bool
    uso: dict[str, int]


class BuscaIn(BaseModel):
    consulta: str = Field(min_length=1, max_length=2000)
    colecao: str | None = None
    limite: int = Field(6, ge=1, le=50)


# ---------------------------------------------------------------------------- rotas
@app.get("/health")
def health() -> dict:
    result = {"api": "ok"}
    try:
        with connection() as conn:
            conn.execute("SELECT 1")
        result["banco"] = "ok"
    except Exception as exc:
        result["banco"] = f"erro: {exc}"
    try:
        info = _state["embedder"].info()
        result["embedding"] = f"ok ({info.get('modelo')})"
        with connection() as conn:
            check_embedding_config(conn, info.get("modelo"))
    except SchemaMismatchError as exc:
        result["embedding"] = f"aviso: {exc}"
    except Exception as exc:
        result["embedding"] = f"erro: {exc}"
    result["llm"] = _state["agent"].health()
    return result


@app.post("/v1/perguntas", response_model=PerguntaOut, dependencies=Protected)
def perguntar(body: PerguntaIn) -> PerguntaOut:
    """Responde uma pergunta usando a documentação indexada."""
    agent: BaseAgent = _state["agent"]
    try:
        answer = agent.ask(
            body.pergunta,
            collection=body.colecao,
            conversa_id=str(body.conversa_id) if body.conversa_id else None,
        )
    except ConversationNotFound:
        raise HTTPException(status_code=404, detail="conversa_id não encontrado.")
    except ConversationProviderMismatch as exc:
        raise HTTPException(status_code=409, detail=str(exc))
    except (AgentConfigError, LLMUnavailableError) as exc:
        raise HTTPException(status_code=503, detail=str(exc))
    except EmbeddingServiceError as exc:
        raise HTTPException(status_code=503, detail=f"Serviço de embedding indisponível: {exc}")
    except anthropic.AuthenticationError:
        raise HTTPException(status_code=500, detail="ANTHROPIC_API_KEY ausente ou inválida no servidor.")
    except anthropic.RateLimitError:
        raise HTTPException(status_code=503, detail="Limite de uso da API do Claude atingido; tente em instantes.")
    except anthropic.APIStatusError as exc:
        status = 503 if exc.status_code >= 500 else 502
        raise HTTPException(status_code=status, detail=f"Erro da API do Claude ({exc.status_code}): {exc.message}")
    except anthropic.APIConnectionError:
        raise HTTPException(status_code=503, detail="Sem conexão com a API do Claude.")
    except anthropic.AnthropicError as exc:  # ex.: chave não configurada
        raise HTTPException(status_code=500, detail=f"Configuração do Claude: {exc}")
    return PerguntaOut(**asdict(answer))


@app.post("/v1/busca", dependencies=Protected)
def busca(body: BuscaIn) -> dict:
    """Busca híbrida (sem LLM): útil para outros agentes ou automações."""
    try:
        hits = hybrid_search(body.consulta, _state["embedder"], collection=body.colecao, k=body.limite)
    except EmbeddingServiceError as exc:
        raise HTTPException(status_code=503, detail=f"Serviço de embedding indisponível: {exc}")
    return {"resultados": [h.to_dict() for h in hits]}


def _embed_in_background(collection: str) -> None:
    try:
        embed_pending(_state["embedder"], collection=collection)
    except Exception:
        log.exception("Falha no embedding em segundo plano (os trechos continuam pendentes).")


@app.post("/v1/documentos", status_code=202, dependencies=Protected)
def enviar_documento(
    background: BackgroundTasks,
    arquivo: Annotated[UploadFile, File(description="Qualquer arquivo de documentação.")],
    colecao: Annotated[str | None, Form()] = None,
    metadata: Annotated[str | None, Form(description="JSON com metadados, ex.: {\"versao\": \"5.2\"}")] = None,
    source: Annotated[str | None, Form(description="Identificador do documento (padrão: nome do arquivo).")] = None,
) -> dict:
    """Recebe um arquivo: extrai e divide agora; o embedding roda em segundo plano."""
    settings = get_settings()
    collection = colecao or settings.default_collection
    filename = PurePath(arquivo.filename or "documento").name
    try:
        meta = json.loads(metadata) if metadata else {}
        if not isinstance(meta, dict):
            raise ValueError
    except ValueError:
        raise HTTPException(status_code=422, detail="metadata deve ser um objeto JSON.")

    limit = settings.upload_max_mb * 1024 * 1024
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / filename
        with path.open("wb") as out:
            shutil.copyfileobj(arquivo.file, out, length=1 << 20)
        if path.stat().st_size > limit:
            raise HTTPException(status_code=413, detail=f"Arquivo maior que {settings.upload_max_mb} MB.")
        status, doc_id = ingest_file(path, collection, source or filename, meta, force=False)

    with connection() as conn:
        doc = conn.execute(
            "SELECT id, collection, source, title, status, chunk_count, error FROM documents WHERE id = %s",
            (doc_id,),
        ).fetchone()
    if status in ("novo", "atualizado"):
        background.add_task(_embed_in_background, collection)
    return {"resultado": status, "documento": doc}


@app.get("/v1/documentos", dependencies=Protected)
def listar_documentos(
    colecao: Annotated[str | None, Query()] = None,
    status: Annotated[str | None, Query(pattern="^(pendente|pronto|erro)$")] = None,
) -> dict:
    filters, params = [], []
    if colecao:
        filters.append("collection = %s")
        params.append(colecao)
    if status:
        filters.append("status = %s")
        params.append(status)
    where = ("WHERE " + " AND ".join(filters)) if filters else ""
    with connection() as conn:
        rows = conn.execute(
            "SELECT id, collection, source, title, mime_type, status, chunk_count, error, metadata, "
            f"created_at, updated_at FROM documents {where} ORDER BY collection, source",
            params,
        ).fetchall()
    return {"documentos": rows}


@app.get("/v1/documentos/{document_id}", dependencies=Protected)
def obter_documento(document_id: int) -> dict:
    with connection() as conn:
        row = conn.execute(
            "SELECT id, collection, source, title, mime_type, status, chunk_count, error, metadata, "
            "created_at, updated_at FROM documents WHERE id = %s",
            (document_id,),
        ).fetchone()
    if row is None:
        raise HTTPException(status_code=404, detail="Documento não encontrado.")
    return row


@app.delete("/v1/documentos/{document_id}", status_code=204, dependencies=Protected)
def remover_documento(document_id: int) -> None:
    if not delete_document(document_id):
        raise HTTPException(status_code=404, detail="Documento não encontrado.")


@app.get("/v1/colecoes", dependencies=Protected)
def colecoes() -> dict:
    with connection() as conn:
        rows = conn.execute(
            """
            SELECT collection AS colecao,
                   count(*) AS documentos,
                   count(*) FILTER (WHERE status = 'pronto') AS prontos,
                   count(*) FILTER (WHERE status = 'pendente') AS pendentes,
                   count(*) FILTER (WHERE status = 'erro') AS com_erro,
                   coalesce(sum(chunk_count), 0) AS trechos
            FROM documents GROUP BY collection ORDER BY collection
            """
        ).fetchall()
    return {"colecoes": rows}
