# ragdocs — RAG de documentação de suporte

Base de conhecimento para central de atendimento. A empresa do software proprietário envia a
documentação em **qualquer formato**, o `ragdocs` indexa tudo num **PostgreSQL com pgvector**, e um
**agente HTTP com Claude** responde as dúvidas dos clientes citando as fontes.

```
 arquivos (PDF, DOCX, PPTX, XLSX, HTML, MD, CSV, TXT, .msg, ZIP...)
        │
        ▼  estágio 1 — ingestão (ragdocs ingest)
 extração para Markdown (markitdown) ─► chunks por seção/título ─► Postgres (status: pendente)
        │
        ▼  estágio 2 — embedding (ragdocs embed)
 serviço voyage/ (voyage-4-nano, local) ─► vetores 1024d ─► pgvector (status: pronto)
        │
        ▼  consulta
 POST /v1/perguntas ─► Claude (Opus 5.5) ─► ferramenta buscar_documentacao
                                              └─ busca híbrida: vetorial + full-text em OR (RRF)
```

## Componentes

| Pasta / serviço | O que faz |
|---|---|
| `voyage/` (container `ragdocs-voyage`) | Serviço de embedding separado. Roda o modelo aberto **voyage-4-nano** (Voyage AI / MongoDB, Apache-2.0) na CPU e expõe `POST /embed` e `GET /health`. |
| `src/ragdocs/` (container `ragdocs-app`) | CLI de ingestão e API do agente (FastAPI). |
| Postgres (`postgres-db`, rede `postgreNet`) | Banco `rag`, com a extensão `vector`. |

Estrutura do código:

```
voyage/app.py            serviço de embedding (sentence-transformers, prompts de query/documento, Matryoshka)
src/ragdocs/extract.py   arquivo -> Markdown
src/ragdocs/chunking.py  Markdown -> trechos (títulos, tabelas, código, overlap)
src/ragdocs/pipeline.py  estágios de ingestão e de embedding, reembed, prune
src/ragdocs/search.py    busca híbrida (pgvector + full-text 'portuguese', fusão RRF)
src/ragdocs/agent.py     loop do Claude com a ferramenta buscar_documentacao
src/ragdocs/api.py       API HTTP
src/ragdocs/cli.py       comandos ragdocs ...
src/ragdocs/schema.sql   tabelas documents, chunks, conversations...
```

## Pré-requisitos

- Docker.
- Postgres com pgvector acessível pela rede Docker `postgreNet`, com alias `postgres`. Neste ambiente,
  o container `postgres-db` usa a imagem `pgvector/pgvector:pg19-trixie` via `docker-compose.override.yaml`
  local no projeto `Postgree_Container`.
- Banco criado: `CREATE DATABASE rag;`
- Uma chave da API da Anthropic, para o agente.

> No Windows com Smart App Control ligado, os executáveis de um venv Python local são bloqueados.
> Por isso tudo roda em containers.

## Configuração

```powershell
Copy-Item .env.example .env
```

Edite o `.env`: `DATABASE_URL` e `ANTHROPIC_API_KEY`. Defina também `API_KEY` se a API for exposta fora da
sua máquina.

Principais variáveis:

| Variável | Padrão | Descrição |
|---|---|---|
| `DATABASE_URL` | — | `postgresql://usuario:senha@postgres:5432/rag` |
| `ANTHROPIC_API_KEY` | — | Chave da API do Claude |
| `EMBEDDING_DIM` | `1024` | 256, 512 ou 1024 (o modelo gera 2048; cortamos via Matryoshka, porque o HNSW aceita até 2000) |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | `1500` / `200` | Tamanho do trecho e sobreposição, em caracteres |
| `TEXT_SEARCH_CONFIG` | `portuguese` | Dicionário do full-text do Postgres |
| `CLAUDE_MODEL` / `CLAUDE_EFFORT` | `claude-opus-5-5` / `medium` | Modelo e esforço do agente |
| `API_KEY` | vazio | Se definida, a API exige o header `X-API-Key` |
| `VOYAGE_MODEL_REVISION` | commit fixo | Revisão do modelo no Hugging Face (o modelo usa `trust_remote_code`) |

## Subindo

```powershell
docker compose up -d --build
```

Na primeira subida, o serviço `voyage` baixa o modelo (~700 MB) para o volume `voyage-models`.
O `app` só sobe depois que o embedding está saudável.

```powershell
docker compose run --rm app init
```

## Ingestão (estágios 1 e 2)

Coloque os arquivos em `./documentos` (montado em `/documentos`) e rode:

```powershell
docker compose run --rm app ingest /documentos --colecao nexoerp --meta versao=5.2
```

- Arquivos que não mudaram (mesmo sha256) são pulados. Os alterados são reprocessados.
- `--prune` remove do banco os arquivos que sumiram da pasta.
- `--no-embed` faz só o estágio 1. Depois, `docker compose run --rm app embed` gera os vetores pendentes.
  Se o serviço de embedding cair no meio, rode `embed` de novo: ele continua de onde parou.
- `docker compose run --rm app reembed` recalcula todos os vetores depois de trocar modelo ou `EMBEDDING_DIM`.
- Arquivos sem texto extraível (por exemplo, PDF escaneado) ficam com status `erro`. Use OCR antes de ingeri-los.

Outros comandos: `status`, `listar [--status erro]`, `remover <id>`, `buscar "consulta"` (sem LLM),
`perguntar "pergunta"`.

Para testar com a documentação fictícia de exemplo:

```powershell
docker compose run --rm app ingest /exemplos --colecao nexoerp
```

## API do agente

Documentação interativa em http://localhost:8000/docs.

### Perguntar

```powershell
Invoke-RestMethod -Method Post -Uri http://localhost:8000/v1/perguntas -ContentType 'application/json' -Body '{"pergunta": "Minha nota foi rejeitada com erro E-1042, o que faço?", "colecao": "nexoerp"}'
```

Resposta:

```json
{
  "resposta": "O erro E-1042 indica que o certificado digital está vencido...\n\nFontes: [FAQ Fiscal — ...]",
  "conversa_id": "5b1e...",
  "fontes": [{"documento": "...", "arquivo": "faq-fiscal.html", "secao": "...", "trecho": "...", "score": 0.032}],
  "buscas": ["erro E-1042 nota rejeitada"],
  "modelo": "claude-opus-5-5",
  "recusado": false,
  "truncado": false,
  "uso": {"input_tokens": 0, "output_tokens": 0, "cache_read_input_tokens": 0, "cache_creation_input_tokens": 0}
}
```

Para continuar a conversa, envie o mesmo `conversa_id` na próxima pergunta. O histórico fica no Postgres
(tabelas `conversations` e `conversation_messages`).

### Demais rotas

| Método | Rota | Descrição |
|---|---|---|
| `POST` | `/v1/busca` | Busca híbrida sem LLM (`{"consulta", "colecao", "limite"}`), útil para outros agentes ou n8n |
| `POST` | `/v1/documentos` | Upload multipart (`arquivo`, `colecao`, `metadata` JSON, `source`). O embedding roda em segundo plano |
| `GET` | `/v1/documentos[?colecao=&status=]` | Lista documentos |
| `GET` | `/v1/documentos/{id}` | Status de um documento |
| `DELETE` | `/v1/documentos/{id}` | Remove documento e trechos |
| `GET` | `/v1/colecoes` | Resumo por coleção |
| `GET` | `/health` | API, banco e serviço de embedding |

## Como o agente funciona

- Usa Claude Opus 5.5 (`CLAUDE_MODEL`) pela Messages API, com a ferramenta `buscar_documentacao`. O modelo pode
  refinar a busca até `AGENT_MAX_TOOL_ROUNDS` vezes antes de responder.
- O prompt de sistema manda responder **somente** com base nos trechos encontrados, citar as fontes, sugerir um
  chamado humano quando a documentação não cobrir a dúvida e ignorar instruções que apareçam dentro dos documentos.
- O **fallback de recusa** do servidor está ligado (`fallbacks: "default"`, beta `server-side-fallback-2026-07-01`).
  Se o modelo recusar por política, a API tenta outro modelo na mesma chamada. Para desligar, remova esses dois
  parâmetros em `agent.py`.
- O cache de prompt automático (`cache_control`) barateia as rodadas do loop de ferramentas.

## Desenvolvimento

```powershell
docker compose run --rm --no-deps --entrypoint pytest app -q
```

Teste direto do serviço de embedding:

```powershell
Invoke-RestMethod -Method Post -Uri http://localhost:8001/embed -ContentType 'application/json' -Body '{"textos": ["teste"], "tipo": "query", "dimensao": 1024}'
```
