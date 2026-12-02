"""Busca híbrida: vetorial (pgvector, cosseno) + textual (full-text do Postgres), fundidas por RRF.

Na parte textual, os trechos que têm TODOS os termos da pergunta vêm primeiro; depois os que têm
só alguns (para ainda achar um código ou nome exato). O ranking textual é descontado pelo tamanho
do trecho, e a lista textual pesa metade da vetorial na fusão. Isso evita que palavras comuns no
material (ex.: "mago" num livro de RPG) empurrem o trecho certo para fora do topo.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

from embedding import EmbeddingClient

from .config import get_settings
from .db import connection, to_pgvector

_RRF_K = 60
_KEYWORD_WEIGHT = 0.5  # peso da lista textual na fusão (a vetorial pesa 1)


@dataclass
class SearchHit:
    chunk_id: int
    document_id: int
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
    k: int | None = None,
    candidates: int | None = None,
) -> list[SearchHit]:
    settings = get_settings()
    k = k or settings.search_top_k
    candidates = max(candidates or settings.search_candidates, k)
    query_vector = to_pgvector(embedder.embed_query(query))

    ts = settings.text_search_config
    sql = f"""
        WITH semantic AS (
            SELECT id, distance, row_number() OVER (ORDER BY distance) AS rnk
            FROM (
                SELECT c.id, c.embedding <=> %(vec)s::vector AS distance
                FROM chunks c
                WHERE c.embedding IS NOT NULL
                ORDER BY c.embedding <=> %(vec)s::vector
                LIMIT %(cand)s
            ) s
        ),
        keyword AS (
            SELECT id, row_number() OVER (ORDER BY all_terms DESC, rank DESC) AS rnk
            FROM (
                SELECT c.id,
                       c.tsv @@ plainto_tsquery('{ts}', %(query)s) AS all_terms,  -- tem todos os termos?
                       ts_rank_cd(c.tsv, q, 2) AS rank                           -- 2 = desconta o tamanho
                -- casa com qualquer termo (OR), para ainda achar um código ou nome exato sozinho
                FROM chunks c,
                     to_tsquery('{ts}', replace(plainto_tsquery('{ts}', %(query)s)::text, ' & ', ' | ')) q
                WHERE c.tsv @@ q
                ORDER BY all_terms DESC, rank DESC
                LIMIT %(cand)s
            ) t
        ),
        fused AS (
            SELECT coalesce(s.id, kw.id) AS id,
                   s.distance,
                   s.rnk AS semantic_rank,
                   kw.rnk AS keyword_rank,
                   coalesce(1.0 / (%(rrf)s + s.rnk), 0) + coalesce(%(kw_weight)s / (%(rrf)s + kw.rnk), 0) AS score
            FROM semantic s
            FULL OUTER JOIN keyword kw ON kw.id = s.id
        )
        SELECT f.id AS chunk_id, f.score, f.distance, f.semantic_rank, f.keyword_rank,
               c.document_id, c.heading, c.content, d.title, d.source
        FROM fused f
        JOIN chunks c ON c.id = f.id
        JOIN documents d ON d.id = c.document_id
        ORDER BY f.score DESC, f.distance ASC NULLS LAST
        LIMIT %(k)s
    """
    params = {
        "vec": query_vector, "query": query, "cand": candidates, "k": k, "rrf": _RRF_K, "kw_weight": _KEYWORD_WEIGHT,
    }
    with connection() as conn:
        conn.execute("SET LOCAL hnsw.ef_search = 100")  # mais candidatos no índice HNSW = busca mais precisa
        rows = conn.execute(sql, params).fetchall()

    return [
        SearchHit(
            chunk_id=r["chunk_id"],
            document_id=r["document_id"],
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
