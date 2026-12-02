"""Conexão com o Postgres (pool psycopg) e criação/checagem do schema."""

from __future__ import annotations

import logging
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from importlib import resources
from string import Template

import psycopg
from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool

from embedding import get_embedding_settings

from .config import get_settings

log = logging.getLogger(__name__)

_pool: ConnectionPool | None = None


class SchemaMismatchError(RuntimeError):
    """A configuração de embedding mudou em relação ao que está gravado no banco."""


def get_pool() -> ConnectionPool:
    global _pool
    if _pool is None:
        _pool = ConnectionPool(
            get_settings().database_url,
            min_size=1,
            max_size=10,
            kwargs={"row_factory": dict_row},
            open=True,
        )
    return _pool


def close_pool() -> None:
    global _pool
    if _pool is not None:
        _pool.close()
        _pool = None


@contextmanager
def connection() -> Iterator[psycopg.Connection]:
    """Conexão do pool numa transação: commit ao sair sem erro, rollback em exceção."""
    with get_pool().connection() as conn:
        yield conn


def to_pgvector(values: Sequence[float]) -> str:
    """Literal de texto aceito pelo pgvector ('[0.1,0.2,...]'), usado com cast ::vector."""
    return "[" + ",".join(f"{v:.7g}" for v in values) + "]"


def init_schema(embedding_model: str | None = None) -> None:
    """Cria extensão, tabelas e índices (idempotente) e registra a config de embedding."""
    settings = get_settings()
    sql = Template(resources.files("ragdocs").joinpath("schema.sql").read_text(encoding="utf-8"))
    ddl = sql.substitute(dim=get_embedding_settings().embedding_dim, ts=settings.text_search_config)
    with connection() as conn:
        conn.execute(ddl)
        check_embedding_config(conn, embedding_model, register=True)
    log.info("Schema pronto (dimensão %s, full-text '%s').", get_embedding_settings().embedding_dim, settings.text_search_config)


def get_config(conn: psycopg.Connection) -> dict[str, str]:
    rows = conn.execute("SELECT key, value FROM rag_config").fetchall()
    return {r["key"]: r["value"] for r in rows}


def set_config(conn: psycopg.Connection, key: str, value: str) -> None:
    conn.execute(
        "INSERT INTO rag_config (key, value) VALUES (%s, %s) "
        "ON CONFLICT (key) DO UPDATE SET value = EXCLUDED.value",
        (key, value),
    )


def check_embedding_config(
    conn: psycopg.Connection, embedding_model: str | None, *, register: bool = False
) -> None:
    """Garante que dimensão e modelo configurados batem com os vetores já gravados."""
    current = get_config(conn)
    stored_dim = current.get("embedding_dim")
    stored_model = current.get("embedding_model")
    if stored_dim and int(stored_dim) != get_embedding_settings().embedding_dim:
        raise SchemaMismatchError(
            f"O banco usa vetores de {stored_dim} dimensões, mas EMBEDDING_DIM={get_embedding_settings().embedding_dim}. "
            "Rode 'ragdocs reembed' para recalcular todos os vetores com a nova dimensão."
        )
    if stored_model and embedding_model and stored_model != embedding_model:
        raise SchemaMismatchError(
            f"Os vetores gravados foram gerados com '{stored_model}', mas o serviço de embedding usa "
            f"'{embedding_model}'. Rode 'ragdocs reembed' para recalcular os vetores."
        )
    if register:
        set_config(conn, "embedding_dim", str(get_embedding_settings().embedding_dim))
        if embedding_model and not stored_model:
            set_config(conn, "embedding_model", embedding_model)
