"""Busca híbrida: vetorial (pgvector, cosseno) + textual (full-text do Postgres), fundidas por RRF."""

from __future__ import annotations

from dataclasses import asdict, dataclass

from .config import get_settings
from .db import connection, to_pgvector
from .embeddings import EmbeddingClient

_RRF_K = 60


@dataclass
class SearchHit:
    chunk_id: int
    document_id: int
    collection: str
    title: str | None
    source: str
    heading: str | None
    content: str
    score: float
    similarity: float | None
    semantic_rank: int | None
    keyword_rank: int | None

    def to_dict(self) -> dict:
        return asdict(self)


def hybrid_search(
    query: str,
    embedder: EmbeddingClient,
    collection: str | None = None,
    k: int | None = None,
    candidates: int | None = None,
) -> list[SearchHit]:
    settings = get_settings()
    k = k or settings.search_top_k
    candidates = max(candidates or settings.search_candidates, k)
    query_vector = to_pgvector(embedder.embed_query(query))

    collection_filter = "AND c.collection = %(collection)s" if collection else ""
    sql = f"""
        WITH semantic AS (
            SELECT id, distance, row_number() OVER (ORDER BY distance) AS rnk
            FROM (
                SELECT c.id, c.embedding <=> %(vec)s::vector AS distance
                FROM chunks c
                WHERE c.embedding IS NOT NULL {collection_filter}
                ORDER BY c.embedding <=> %(vec)s::vector
                LIMIT %(cand)s
            ) s
        ),
        keyword AS (
            SELECT id, row_number() OVER (ORDER BY rank DESC) AS rnk
            FROM (
                SELECT c.id, ts_rank_cd(c.tsv, q) AS rank
                -- termos em OR: basta casar um termo (ex.: o código de erro); ts_rank_cd ordena por relevância
                FROM chunks c,
                     to_tsquery('{settings.text_search_config}',
                                replace(plainto_tsquery('{settings.text_search_config}', %(query)s)::text, ' & ', ' | ')) q
                WHERE c.tsv @@ q {collection_filter}
                ORDER BY rank DESC
                LIMIT %(cand)s
            ) t
        ),
        fused AS (
            SELECT coalesce(s.id, kw.id) AS id,
                   s.distance,
                   s.rnk AS semantic_rank,
                   kw.rnk AS keyword_rank,
                   coalesce(1.0 / (%(rrf)s + s.rnk), 0) + coalesce(1.0 / (%(rrf)s + kw.rnk), 0) AS score
            FROM semantic s
            FULL OUTER JOIN keyword kw ON kw.id = s.id
        )
        SELECT f.id AS chunk_id, f.score, f.distance, f.semantic_rank, f.keyword_rank,
               c.document_id, c.collection, c.heading, c.content, d.title, d.source
        FROM fused f
        JOIN chunks c ON c.id = f.id
        JOIN documents d ON d.id = c.document_id
        ORDER BY f.score DESC, f.distance ASC NULLS LAST
        LIMIT %(k)s
    """
    params = {"vec": query_vector, "query": query, "collection": collection, "cand": candidates, "k": k, "rrf": _RRF_K}
    with connection() as conn:
        # Mais candidatos no HNSW e busca iterativa (pgvector >= 0.8) para que o filtro
        # por coleção não reduza o número de resultados.
        conn.execute("SET LOCAL hnsw.ef_search = 100")
        conn.execute("SET LOCAL hnsw.iterative_scan = relaxed_order")
        rows = conn.execute(sql, params).fetchall()

    return [
        SearchHit(
            chunk_id=r["chunk_id"],
            document_id=r["document_id"],
            collection=r["collection"],
            title=r["title"],
            source=r["source"],
            heading=r["heading"],
            content=r["content"],
            score=float(r["score"]),
            similarity=None if r["distance"] is None else round(1.0 - float(r["distance"]), 4),
            semantic_rank=r["semantic_rank"],
            keyword_rank=r["keyword_rank"],
        )
        for r in rows
    ]
