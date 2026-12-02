"""CLI: ragdocs init | ingest | embed | reembed | status | listar | remover | buscar | perguntar | serve"""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path
from typing import Annotated, Optional

import typer

from .config import get_settings

app = typer.Typer(help="RAG para qualquer assunto: indexa documentos (Postgres + pgvector + voyage-4-nano) e responde com um LLM local via Ollama.",
                  no_args_is_help=True, add_completion=False)


def _setup_logging(verbose: bool) -> None:
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        stream=sys.stderr,
    )
    for noisy in ("httpx", "httpcore", "pdfminer"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


@app.callback()
def main(verbose: Annotated[bool, typer.Option("--verbose", "-v", help="Log detalhado.")] = False) -> None:
    _setup_logging(verbose)


def _parse_meta(items: list[str]) -> dict:
    meta = {}
    for item in items:
        if "=" not in item:
            raise typer.BadParameter(f"Use chave=valor (recebido: {item!r})", param_hint="--meta")
        key, value = item.split("=", 1)
        meta[key.strip()] = value.strip()
    return meta


@app.command()
def init() -> None:
    """Cria a extensão pgvector, as tabelas e os índices no banco."""
    from .db import init_schema
    from embedding import make_embedder

    model = None
    client = make_embedder(max_attempts=1)
    try:
        model = client.info().get("modelo")
    except Exception as exc:
        typer.secho(f"Aviso: serviço de embedding indisponível ({exc}); modelo será registrado depois.",
                    fg="yellow", err=True)
    finally:
        client.close()
    init_schema(model)
    typer.secho("Banco pronto.", fg="green")


@app.command()
def ingest(
    paths: Annotated[list[Path], typer.Argument(help="Arquivos ou pastas (recursivo).", exists=True)],
    colecao: Annotated[Optional[str], typer.Option("--colecao", "-c", help="Coleção (ex.: produto/cliente).")] = None,
    meta: Annotated[list[str], typer.Option("--meta", "-m", help="Metadado chave=valor (repetível).")] = [],
    force: Annotated[bool, typer.Option(help="Reprocessa mesmo se o arquivo não mudou.")] = False,
    prune: Annotated[bool, typer.Option(help="Remove do banco arquivos que sumiram da pasta.")] = False,
    no_embed: Annotated[bool, typer.Option("--no-embed", help="Só extrai e divide (embedding depois).")] = False,
) -> None:
    """Estágio 1 (extração + chunks) e, em seguida, estágio 2 (embedding)."""
    from .db import init_schema
    from .pipeline import ingest_path

    init_schema()
    collection = colecao or get_settings().default_collection
    metadata = _parse_meta(meta)
    total_falhas = 0
    for root in paths:
        report = ingest_path(root, collection, metadata, force=force, prune=prune)
        total_falhas += len(report.falhas)
        typer.echo(
            f"{root}: {report.novos} novo(s), {report.atualizados} atualizado(s), "
            f"{report.inalterados} inalterado(s), {report.removidos} removido(s), {len(report.falhas)} falha(s)"
        )
        for source, erro in report.falhas:
            typer.secho(f"  ✗ {source}: {erro}", fg="red", err=True)
    if not no_embed:
        _run_embed(collection)
    if total_falhas:
        raise typer.Exit(code=1)


def _run_embed(collection: str | None) -> None:
    from .pipeline import embed_pending

    typer.echo("Gerando embeddings...")
    report = embed_pending(collection=collection, on_batch=lambda n: typer.echo(f"  {n} trecho(s) vetorizados"))
    typer.secho(f"Embedding concluído: {report.trechos} trecho(s), {report.documentos_prontos} documento(s) prontos.",
                fg="green")


@app.command()
def embed(colecao: Annotated[Optional[str], typer.Option("--colecao", "-c")] = None) -> None:
    """Estágio 2: gera vetores para os trechos pendentes."""
    _run_embed(colecao)


@app.command()
def reembed() -> None:
    """Recalcula todos os vetores (após trocar o modelo ou EMBEDDING_DIM)."""
    from .pipeline import reembed_all

    report = reembed_all()
    typer.secho(f"Reembed concluído: {report.trechos} trecho(s).", fg="green")


@app.command()
def status() -> None:
    """Resumo por coleção e status."""
    from .db import connection, get_config

    with connection() as conn:
        rows = conn.execute(
            """
            SELECT d.collection, d.status, count(*) AS documentos, coalesce(sum(d.chunk_count), 0) AS trechos
            FROM documents d GROUP BY 1, 2 ORDER BY 1, 2
            """
        ).fetchall()
        pending = conn.execute("SELECT count(*) AS n FROM chunks WHERE embedding IS NULL").fetchone()["n"]
        config = get_config(conn)
    typer.echo(f"Embedding: {config.get('embedding_model', '?')} ({config.get('embedding_dim', '?')} dimensões)")
    if not rows:
        typer.echo("Nenhum documento.")
    for r in rows:
        typer.echo(f"{r['collection']:<24} {r['status']:<9} {r['documentos']:>5} documento(s) {r['trechos']:>7} trecho(s)")
    typer.echo(f"Trechos aguardando embedding: {pending}")


@app.command()
def listar(
    colecao: Annotated[Optional[str], typer.Option("--colecao", "-c")] = None,
    status: Annotated[Optional[str], typer.Option("--status", "-s", help="pendente | pronto | erro")] = None,
) -> None:
    """Lista os documentos."""
    from .db import connection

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
            f"SELECT id, collection, source, title, status, chunk_count, error FROM documents {where} "
            "ORDER BY collection, source",
            params,
        ).fetchall()
    for r in rows:
        line = f"{r['id']:>5}  {r['collection']:<16} {r['status']:<9} {r['chunk_count']:>4}  {r['source']}"
        if r["error"]:
            line += f"  ({r['error']})"
        typer.echo(line)


@app.command()
def remover(document_id: Annotated[int, typer.Argument(help="ID do documento (veja 'listar').")]) -> None:
    """Remove um documento e seus trechos."""
    from .pipeline import delete_document

    if not delete_document(document_id):
        typer.secho("Documento não encontrado.", fg="red", err=True)
        raise typer.Exit(code=1)
    typer.secho("Removido.", fg="green")


@app.command()
def zerar(
    colecao: Annotated[Optional[str], typer.Option("--colecao", "-c", help="Apaga só esta coleção.")] = None,
    sim: Annotated[bool, typer.Option("--sim", help="Confirma sem perguntar.")] = False,
) -> None:
    """Apaga documentos, trechos e conversas (tudo, ou só uma coleção). Não tem volta."""
    from .db import connection, init_schema

    alvo = f"a coleção '{colecao}'" if colecao else "TODA a base (documentos, trechos, conversas e config de embedding)"
    if not sim and not typer.confirm(f"Apagar {alvo}? Não tem volta.", default=False):
        raise typer.Abort()
    init_schema()
    with connection() as conn:
        if colecao:
            docs = conn.execute("DELETE FROM documents WHERE collection = %s", (colecao,)).rowcount
            convs = conn.execute("DELETE FROM conversations WHERE collection = %s", (colecao,)).rowcount
        else:
            docs = conn.execute("SELECT count(*) AS n FROM documents").fetchone()["n"]
            convs = conn.execute("SELECT count(*) AS n FROM conversations").fetchone()["n"]
            conn.execute(
                "TRUNCATE documents, chunks, conversations, conversation_messages, rag_config RESTART IDENTITY"
            )
    typer.secho(f"Apagado: {docs} documento(s) e {convs} conversa(s) de {alvo}.", fg="green")


@app.command()
def buscar(
    consulta: Annotated[str, typer.Argument()],
    colecao: Annotated[Optional[str], typer.Option("--colecao", "-c")] = None,
    k: Annotated[int, typer.Option("-k", help="Quantidade de resultados.")] = 5,
) -> None:
    """Busca híbrida direto no banco (sem LLM), para depuração."""
    from embedding import make_embedder
    from .search import hybrid_search

    client = make_embedder()
    try:
        hits = hybrid_search(consulta, client, collection=colecao, k=k)
    finally:
        client.close()
    if not hits:
        typer.echo("Nada encontrado.")
    for i, h in enumerate(hits, 1):
        typer.secho(
            f"[{i}] score={h.score:.4f} sim={h.similarity} sem#={h.semantic_rank} txt#={h.keyword_rank} "
            f"| {h.title} — {h.heading or ''} ({h.source})",
            fg="cyan",
        )
        preview = h.content if len(h.content) <= 400 else h.content[:400] + "…"
        typer.echo(preview + "\n")


@app.command()
def perguntar(
    pergunta: Annotated[str, typer.Argument()],
    colecao: Annotated[Optional[str], typer.Option("--colecao", "-c")] = None,
    conversa: Annotated[Optional[str], typer.Option("--conversa", help="conversa_id para continuar.")] = None,
    json_output: Annotated[bool, typer.Option("--json", help="Saída em JSON.")] = False,
) -> None:
    """Pergunta ao agente (LLM + RAG) pelo terminal."""
    from dataclasses import asdict

    from .agent import Agent
    from embedding import make_embedder

    client = make_embedder()
    try:
        answer = Agent(client).ask(pergunta, collection=colecao, conversa_id=conversa)
    finally:
        client.close()
    if json_output:
        typer.echo(json.dumps(asdict(answer), ensure_ascii=False, indent=2))
        return
    typer.echo(answer.resposta)
    typer.secho(f"\nconversa_id={answer.conversa_id} modelo={answer.modelo} buscas={answer.buscas}", fg="bright_black")


@app.command()
def serve(
    host: Annotated[str, typer.Option()] = "0.0.0.0",
    port: Annotated[int, typer.Option()] = 8000,
) -> None:
    """Sobe a API HTTP do agente."""
    import uvicorn

    uvicorn.run("ragdocs.api:app", host=host, port=port, log_level="info")
