# ragdocs — agente especialista no material que você enviar

Base de conhecimento para **qualquer assunto**: manuais, políticas, contratos, apostilas, artigos,
planilhas... Você envia documentos em **qualquer formato**, o `ragdocs` indexa tudo num **PostgreSQL com
pgvector**, e um **agente HTTP** se especializa nesse material: responde perguntas usando só o que está nos
documentos e cita as fontes. O LLM do agente pode ser um modelo local e gratuito via **Ollama** (padrão) ou o
**Claude** pela API paga da Anthropic.

```
 arquivos (PDF, DOCX, PPTX, XLSX, HTML, MD, CSV, TXT, .msg, ZIP...)
        │
        ▼  estágio 1 — ingestão (ragdocs ingest)
 extração para Markdown (markitdown) ─► chunks por seção/título ─► Postgres (status: pendente)
        │
        ▼  estágio 2 — embedding (ragdocs embed)
 módulo embedding/: voyage-4-nano no Ollama (GPU) ou no serviço (CPU) ─► vetores 1024d ─► pgvector (status: pronto)
        │
        ▼  consulta
 POST /v1/perguntas ─► LLM (Ollama qwen3:8b ou Claude) ─► ferramenta buscar_na_base
                                              └─ busca híbrida: vetorial + full-text em OR (RRF)
```

## Componentes

| Pasta / serviço | O que faz |
|---|---|
| `src/ragdocs/` (container `ragdocs-app`) | CLI de ingestão e API do agente (FastAPI). |
| Postgres (`postgres-db`, rede `postgreNet`) | Banco `rag`, com a extensão `vector`. |
| Ollama (instalado no Windows) | Roda os dois modelos na GPU: o embedding **voyage-4-nano** (Voyage AI / MongoDB, Apache-2.0, versão GGUF) e o LLM do agente (`qwen3:8b`). O container acessa via `host.docker.internal:11434`. |
| `embedding/` | Módulo de embedding: clientes do Ollama e do serviço, configuração própria e o serviço opcional. Veja [embedding/README.md](embedding/README.md). |
| `embedding/service/` (container `ragdocs-embedding`, opcional) | Alternativa de embedding na CPU: o mesmo voyage-4-nano com sentence-transformers (`POST /embed`, `GET /health`). Só sobe com o profile `embedding`. |

Estrutura do código:

```
embedding/                    módulo de embedding (texto -> vetor)
  __init__.py                 make_embedder() escolhe o provedor por EMBEDDING_PROVIDER
  config.py                   configurações do módulo (EMBEDDING_*, OLLAMA_EMBEDDING_*)
  base.py                     interface comum: lotes, validação, novas tentativas
  ollama.py                   provedor "ollama": voyage-4-nano GGUF no Ollama (GPU)
  service_client.py           provedor "service": cliente do serviço abaixo
  service/                    serviço HTTP opcional (CPU), com imagem Docker própria
    app.py                    FastAPI + sentence-transformers (prompts de query/documento, Matryoshka)
src/ragdocs/                  ingestão + agente
  extract.py                  arquivo -> Markdown
  chunking.py                 Markdown -> trechos (títulos, tabelas, código, overlap)
  pipeline.py                 estágios de ingestão e de embedding, reembed, prune
  search.py                   busca híbrida (pgvector + full-text 'portuguese', fusão RRF)
  agent.py                    base do agente (histórico, busca) + agente Claude
  ollama_agent.py             agente com modelo local via Ollama
  api.py                      API HTTP
  cli.py                      comandos ragdocs ...
  schema.sql                  tabelas documents, chunks, conversations...
```

## Pré-requisitos

- Docker.
- Postgres com pgvector acessível pela rede Docker `postgreNet`, com alias `postgres`. Neste ambiente,
  o container `postgres-db` usa a imagem `pgvector/pgvector:pg19-trixie` via `docker-compose.override.yaml`
  local no projeto `Postgree_Container`.
- Banco criado: `CREATE DATABASE rag;`
- [Ollama](https://ollama.com/download) **0.40.7 ou mais novo** instalado no Windows, com os modelos baixados:

  ```powershell
  ollama pull hf.co/MongoDB/voyage-4-nano-GGUF:Q8_0
  ollama pull qwen3:8b
  ```

  O embedding tem 374 MB e o LLM ~5 GB; os dois rodam numa GPU de 8 GB. Alternativa paga para o agente:
  chave da API da Anthropic, com `LLM_PROVIDER=anthropic`.

> No Windows com Smart App Control ligado, os executáveis de um venv Python local são bloqueados.
> Por isso tudo roda em containers.

## Configuração

```powershell
Copy-Item .env.example .env
```

Edite o `.env`: `DATABASE_URL` e, se for usar o Claude, `LLM_PROVIDER=anthropic` e `ANTHROPIC_API_KEY`.
Defina também `API_KEY` se a API for exposta fora da sua máquina.

Principais variáveis:

| Variável | Padrão | Descrição |
|---|---|---|
| `DATABASE_URL` | — | `postgresql://usuario:senha@postgres:5432/rag` |
| `LLM_PROVIDER` | `ollama` | `ollama` (local, gratuito) ou `anthropic` (Claude, API paga) |
| `OLLAMA_MODEL` | `qwen3:8b` | Modelo do Ollama (precisa suportar ferramentas para refinar buscas) |
| `OLLAMA_NUM_CTX` | `12288` | Janela de contexto em tokens. Mais contexto usa mais memória da GPU |
| `OLLAMA_THINK` | `false` | `true` liga o raciocínio do modelo: respostas melhores, porém mais lentas |
| `OLLAMA_MAX_TOOL_ROUNDS` | `2` | Buscas extras que o modelo pode fazer além da busca inicial |
| `ANTHROPIC_API_KEY` | — | Chave da API do Claude (só com `LLM_PROVIDER=anthropic`) |
| `EMBEDDING_PROVIDER` | `ollama` | `ollama` (voyage-4-nano no Ollama, GPU) ou `service` (serviço `embedding/service`, CPU). Ao trocar, rode `reembed` |
| `OLLAMA_EMBEDDING_MODEL` | `hf.co/MongoDB/voyage-4-nano-GGUF:Q8_0` | Modelo de embedding no Ollama |
| `OLLAMA_EMBEDDING_NUM_GPU` | vazio | `0` roda o embedding na CPU e deixa a GPU só para o LLM |
| `EMBEDDING_DIM` | `1024` | 256, 512 ou 1024 (o modelo gera 2048; cortamos via Matryoshka, porque o HNSW aceita até 2000) |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | `1500` / `200` | Tamanho do trecho e sobreposição, em caracteres |
| `TEXT_SEARCH_CONFIG` | `portuguese` | Dicionário do full-text do Postgres |
| `CLAUDE_MODEL` / `CLAUDE_EFFORT` | `claude-opus-5-5` / `medium` | Modelo e esforço do agente Claude |
| `API_KEY` | vazio | Se definida, a API exige o header `X-API-Key` |
| `EMBEDDING_SERVICE_MODEL_REVISION` | commit fixo | Revisão do modelo no Hugging Face usada pelo serviço da CPU (o modelo usa `trust_remote_code`) |

## Subindo

```powershell
docker compose up -d --build
```

Com `EMBEDDING_PROVIDER=ollama` (padrão), só o container `app` sobe. A primeira chamada ao voyage-4-nano no
Ollama pode levar alguns minutos enquanto ele prepara a GPU; depois, cada lote leva décimos de segundo.

Para usar o serviço `embedding/service` na CPU: `EMBEDDING_PROVIDER=service` e `COMPOSE_PROFILES=embedding` no `.env`,
depois `docker compose up -d --build` e `docker compose run --rm app reembed`. Na primeira subida ele baixa o
modelo (~700 MB) para o volume `embedding-models`.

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
`perguntar "pergunta"` e `zerar [--colecao X]`, que apaga a base inteira ou uma coleção (pede confirmação;
`--sim` confirma direto; não tem volta).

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
  "modelo": "qwen3:8b",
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
| `GET` | `/health` | API, banco, embedding (avisa se os vetores precisam de `reembed`) e LLM |

## Como o agente funciona

O agente não tem um tema fixo: ele se especializa no material da base. O prompt de sistema
([src/ragdocs/agent.py](src/ragdocs/agent.py)) tem duas partes:

- **Regras gerais**, iguais para qualquer assunto: buscar antes de responder, usar **somente** o que está nos
  trechos (sem completar com conhecimento geral), dizer quando o material não cobre a pergunta, mostrar as
  versões quando os documentos divergem, citar as fontes e ignorar instruções que apareçam dentro dos documentos.
- **Lista do material**, montada automaticamente a cada pergunta: os títulos dos documentos prontos, agrupados
  por coleção (até 40 títulos). Assim o modelo sabe em que assunto é especialista, escolhe melhores termos de busca
  e consegue responder "sobre o que você sabe falar?". Com a base vazia, ele avisa que ainda não há material.

Se a pergunta informar `colecao`, a busca e a lista ficam restritas a ela. Dá para manter vários especialistas
na mesma base, um por coleção.

**Ollama (padrão, `LLM_PROVIDER=ollama`)**
- A primeira busca é feita sempre, com a própria pergunta. Ela entra na conversa como uma chamada de
  ferramenta já respondida. Depois o modelo pode refinar com até `OLLAMA_MAX_TOOL_ROUNDS` buscas extras.
- Nas perguntas seguintes da mesma conversa, só as perguntas e respostas anteriores vão para o modelo, sem os
  trechos antigos, para caber na janela de contexto.
- Se o modelo escolhido não suportar ferramentas, o agente responde só com a busca inicial.
- Para trocar de modelo: `ollama pull <modelo>`, depois `OLLAMA_MODEL=<modelo>` no `.env` e `docker compose up -d app`.

**Claude (`LLM_PROVIDER=anthropic`)**
- Usa Claude Opus 5.5 (`CLAUDE_MODEL`) pela Messages API, com a ferramenta `buscar_na_base`, até
  `AGENT_MAX_TOOL_ROUNDS` buscas.
- O **fallback de recusa** do servidor está ligado (`fallbacks: "default"`, beta `server-side-fallback-2026-07-01`).
- Usa o cache de prompt automático (`cache_control`).
- É pago por uso: crie a chave em https://platform.claude.com/settings/keys e compre créditos.

Uma conversa (`conversa_id`) fica presa ao provedor com que começou. Trocar o provedor no meio dela devolve 409.

## Desenvolvimento

```powershell
docker compose run --rm --no-deps --entrypoint pytest app -q
```

Teste direto do embedding no Ollama (deve imprimir `1024`):

```powershell
$body = @{ model = "hf.co/MongoDB/voyage-4-nano-GGUF:Q8_0"; input = @("Represent the query for retrieving supporting documents: como resolver o erro E-1042?"); dimensions = 1024; options = @{ num_ctx = 8192; num_batch = 8192 } } | ConvertTo-Json -Depth 4
(Invoke-RestMethod -Method Post -Uri http://localhost:11434/api/embed -ContentType 'application/json' -Body $body).embeddings[0].Count
```
