"""Pipeline em estágios: (1) ingestão = extração + chunking; (2) embedding.

O estágio 1 grava documentos e trechos sem vetor (status 'pendente').
O estágio 2 busca trechos com embedding NULL, gera os vetores com o módulo embedding/
e grava. Se o serviço cair no meio, nada se perde: basta rodar o embedding de novo.
"""

from __future__ import annotations

import hashlib
import json
import logging
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from pathlib import Path

import psycopg

from embedding import EmbeddingClient, get_embedding_settings, make_embedder

from .chunking import chunk_markdown
from .config import get_settings
from .db import check_embedding_config, connection, set_config, to_pgvector
from .extract import ExtractionError, extract

log = logging.getLogger(__name__)

_SKIP_DIRS = {".git", ".svn", "__pycache__", "node_modules", ".venv"}


@dataclass
class IngestReport:
    novos: int = 0
    atualizados: int = 0
    inalterados: int = 0
    removidos: int = 0
    falhas: list[tuple[str, str]] = field(default_factory=list)

    def merge_status(self, status: str) -> None:
        if status == "novo":
            self.novos += 1
        elif status == "atualizado":
            self.atualizados += 1
        elif status == "inalterado":
            self.inalterados += 1


@dataclass
class EmbedReport:
    trechos: int = 0
    documentos_prontos: int = 0


def _is_hidden_or_temp(path: Path) -> bool:
    return path.name.startswith((".", "~$")) or path.name.endswith(("~", ".tmp"))


def discover_files(root: Path) -> list[tuple[Path, str]]:
    """Lista (arquivo, source) — source é o caminho relativo à pasta informada."""
    if root.is_file():
        return [(root, root.name)]
    files: list[tuple[Path, str]] = []
    for path in sorted(root.rglob("*")):
        if not path.is_file() or _is_hidden_or_temp(path):
            continue
        if any(part in _SKIP_DIRS for part in path.relative_to(root).parts[:-1]):
            continue
        files.append((path, path.relative_to(root).as_posix()))
    return files


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def ingest_file(
    path: Path,
    collection: str,
    source: str,
    metadata: dict | None = None,
    force: bool = False,
) -> tuple[str, int | None]:
    """Estágio 1 para um arquivo. Retorna (status, document_id).

    status: 'novo' | 'atualizado' | 'inalterado' | 'erro'
    """
    settings = get_settings()
    digest = sha256_file(path)
    meta = json.dumps(metadata or {}, ensure_ascii=False)

    with connection() as conn:
        existing = conn.execute(
            "SELECT id, content_hash, status FROM documents WHERE collection = %s AND source = %s",
            (collection, source),
        ).fetchone()
    if existing and existing["content_hash"] == digest and existing["status"] != "erro" and not force:
        return "inalterado", existing["id"]

    status = "atualizado" if existing else "novo"
    try:
        extracted = extract(path)
        if not extracted.text:
            raise ExtractionError(
                "nenhum texto extraído (PDF escaneado ou imagem? é preciso OCR antes de ingerir)"
            )
        chunks = chunk_markdown(extracted.text, settings.chunk_size, settings.chunk_overlap)
    except ExtractionError as exc:
        with connection() as conn:
            doc_id = _upsert_document(
                conn, collection, source, path.stem, None, digest, path.stat().st_size, meta,
                status="erro", error=str(exc), chunk_count=0,
            )
            conn.execute("DELETE FROM chunks WHERE document_id = %s", (doc_id,))
        log.warning("Falha ao extrair %s: %s", source, exc)
        return "erro", doc_id

    with connection() as conn:
        doc_id = _upsert_document(
            conn, collection, source, extracted.title, extracted.mime_type, digest,
            path.stat().st_size, meta, status="pendente", error=None, chunk_count=len(chunks),
        )
        conn.execute("DELETE FROM chunks WHERE document_id = %s", (doc_id,))
        with conn.cursor() as cur:
            cur.executemany(
                "INSERT INTO chunks (document_id, collection, chunk_index, heading, content) "
                "VALUES (%s, %s, %s, %s, %s)",
                [(doc_id, collection, c.index, c.heading, c.content) for c in chunks],
            )
    log.info("%s: %s (%d trechos)", status.capitalize(), source, len(chunks))
    return status, doc_id


def _upsert_document(
    conn: psycopg.Connection,
    collection: str,
    source: str,
    title: str | None,
    mime_type: str | None,
    digest: str,
    size: int,
    metadata_json: str,
    *,
    status: str,
    error: str | None,
    chunk_count: int,
) -> int:
    row = conn.execute(
        """
        INSERT INTO documents
            (collection, source, title, mime_type, content_hash, size_bytes, metadata, status, error, chunk_count)
        VALUES (%s, %s, %s, %s, %s, %s, %s::jsonb, %s, %s, %s)
        ON CONFLICT (collection, source) DO UPDATE SET
            title = EXCLUDED.title,
            mime_type = EXCLUDED.mime_type,
            content_hash = EXCLUDED.content_hash,
            size_bytes = EXCLUDED.size_bytes,
            metadata = documents.metadata || EXCLUDED.metadata,
            status = EXCLUDED.status,
            error = EXCLUDED.error,
            chunk_count = EXCLUDED.chunk_count,
            updated_at = now()
        RETURNING id
        """,
        (collection, source, title, mime_type, digest, size, metadata_json, status, error, chunk_count),
    ).fetchone()
    return row["id"]


def ingest_path(
    root: Path,
    collection: str,
    metadata: dict | None = None,
    force: bool = False,
    prune: bool = False,
    on_file: Callable[[str, str], None] | None = None,
) -> IngestReport:
    """Estágio 1 para uma pasta (recursivo) ou um arquivo."""
    report = IngestReport()
    files = discover_files(root)
    for path, source in files:
        try:
            status, _ = ingest_file(path, collection, source, metadata, force)
        except Exception as exc:  # um arquivo ruim não interrompe o lote
            log.exception("Erro inesperado em %s", source)
            status = "erro"
            report.falhas.append((source, str(exc)))
        else:
            if status == "erro":
                report.falhas.append((source, "falha na extração (veja 'ragdocs listar --status erro')"))
        report.merge_status(status)
        if on_file:
            on_file(source, status)

    if prune and root.is_dir():
        report.removidos = prune_missing(collection, {source for _, source in files})
    return report


def prune_missing(collection: str, keep_sources: Iterable[str]) -> int:
    """Remove da coleção os documentos cujo arquivo não existe mais na pasta."""
    keep = list(keep_sources)
    with connection() as conn:
        rows = conn.execute(
            "DELETE FROM documents WHERE collection = %s AND NOT (source = ANY(%s)) RETURNING source",
            (collection, keep),
        ).fetchall()
    for row in rows:
        log.info("Removido (não existe mais na pasta): %s", row["source"])
    return len(rows)


def _embedding_text(title: str | None, heading: str | None, content: str) -> str:
    """Texto enviado ao modelo: o trecho com o contexto de documento e seção."""
    header = [f"Documento: {title}"] if title else []
    if heading:
        header.append(f"Seção: {heading}")
    return "\n".join(header) + ("\n\n" if header else "") + content


def embed_pending(
    client: EmbeddingClient | None = None,
    collection: str | None = None,
    batch_size: int = 64,
    on_batch: Callable[[int], None] | None = None,
) -> EmbedReport:
    """Estágio 2: gera vetores para todos os trechos pendentes."""
    own_client = client is None
    client = client or make_embedder()
    report = EmbedReport()
    try:
        with connection() as conn:
            check_embedding_config(conn, client.model, register=True)
        while True:
            with connection() as conn:
                filters, params = ["c.embedding IS NULL", "d.status <> 'erro'"], []
                if collection:
                    filters.append("c.collection = %s")
                    params.append(collection)
                rows = conn.execute(
                    f"""
                    SELECT c.id, c.document_id, c.heading, c.content, d.title
                    FROM chunks c JOIN documents d ON d.id = c.document_id
                    WHERE {' AND '.join(filters)}
                    ORDER BY c.id
                    LIMIT %s
                    FOR UPDATE OF c SKIP LOCKED
                    """,
                    (*params, batch_size),
                ).fetchall()
                if not rows:
                    break
                vectors = client.embed_documents(
                    [_embedding_text(r["title"], r["heading"], r["content"]) for r in rows]
                )
                with conn.cursor() as cur:
                    cur.executemany(
                        "UPDATE chunks SET embedding = %s::vector, embedded_at = now() WHERE id = %s",
                        [(to_pgvector(vec), r["id"]) for r, vec in zip(rows, vectors)],
                    )
                done = conn.execute(
                    """
                    UPDATE documents d SET status = 'pronto', error = NULL, updated_at = now()
                    WHERE d.id = ANY(%s) AND d.status = 'pendente'
                      AND NOT EXISTS (SELECT 1 FROM chunks c WHERE c.document_id = d.id AND c.embedding IS NULL)
                    RETURNING d.id
                    """,
                    (list({r["document_id"] for r in rows}),),
                ).fetchall()
            report.trechos += len(rows)
            report.documentos_prontos += len(done)
            if on_batch:
                on_batch(report.trechos)
    finally:
        if own_client:
            client.close()
    return report


def reembed_all(client: EmbeddingClient | None = None) -> EmbedReport:
    """Troca de modelo/dimensão: zera os vetores, ajusta a coluna e recalcula tudo."""
    settings = get_settings()
    own_client = client is None
    client = client or make_embedder()
    try:
        with connection() as conn:
            conn.execute("DROP INDEX IF EXISTS chunks_embedding_hnsw")
            conn.execute(
                f"ALTER TABLE chunks ALTER COLUMN embedding TYPE vector({int(get_embedding_settings().embedding_dim)}) USING NULL"
            )
            conn.execute("UPDATE chunks SET embedded_at = NULL")
            conn.execute("UPDATE documents SET status = 'pendente', updated_at = now() WHERE status = 'pronto'")
            conn.execute(
                "CREATE INDEX chunks_embedding_hnsw ON chunks USING hnsw (embedding vector_cosine_ops)"
            )
            set_config(conn, "embedding_dim", str(get_embedding_settings().embedding_dim))
            set_config(conn, "embedding_model", client.model)
        return embed_pending(client)
    finally:
        if own_client:
            client.close()


def delete_document(document_id: int) -> bool:
    with connection() as conn:
        row = conn.execute("DELETE FROM documents WHERE id = %s RETURNING id", (document_id,)).fetchone()
    return row is not None
