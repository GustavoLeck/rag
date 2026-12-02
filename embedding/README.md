# Módulo `embedding`

Transforma texto em vetores (listas de 1024 números) que representam o **significado** do texto.
Textos com sentido parecido geram vetores próximos, mesmo com palavras diferentes. É isso que
permite ao `ragdocs` achar o trecho certo da documentação para uma pergunta.

```
INDEXAÇÃO (ragdocs ingest / embed)
  trecho ──► "Documento: FAQ Fiscal / Seção: E-1042 + texto"
         ──► embed_documents() ──► coluna chunks.embedding (pgvector)

PERGUNTA (POST /v1/perguntas)
  "Minha nota deu E-1042" ──► embed_query() ──► pgvector acha os trechos mais próximos (cosseno)
```

## Uso

```python
from embedding import make_embedder

embedder = make_embedder()                                 # provedor de EMBEDDING_PROVIDER
vetores = embedder.embed_documents(["trecho 1", "trecho 2"])  # para indexar
consulta = embedder.embed_query("como emitir nota?")          # para buscar
embedder.info()                                             # {"modelo": ..., ...}
embedder.close()
```

## Modelo: voyage-4-nano

Modelo aberto da Voyage AI (MongoDB), licença Apache-2.0, ~340M de parâmetros, multilíngue, até 32K tokens.

- **Dois prompts.** Perguntas e trechos recebem prefixos diferentes: "Represent the query for retrieving
  supporting documents: " e "Represent the document for retrieval: ". Uma pergunta curta e um parágrafo
  longo não são o mesmo tipo de texto, e o modelo foi treinado para aproximar um do outro.
- **1024 dimensões.** O modelo gera 2048 números, treinados (Matryoshka) para que os primeiros N já
  funcionem sozinhos. Cortamos para 1024 e renormalizamos, porque o índice HNSW do pgvector aceita até 2000.

## Provedores (`EMBEDDING_PROVIDER`)

| Provedor | Arquivo | Onde roda | Como |
|---|---|---|---|
| `ollama` (padrão) | [ollama.py](ollama.py) | Ollama no Windows, GPU | `POST /api/embed` com o modelo `hf.co/MongoDB/voyage-4-nano-GGUF:Q8_0`, prefixos, texto em Unicode NFC e `dimensions: 1024`. Contexto limitado a 8K tokens para reservar só ~1,3 GB da GPU |
| `service` | [service_client.py](service_client.py) → [service/app.py](service/app.py) | Container `ragdocs-embedding`, CPU | O mesmo modelo com sentence-transformers. O serviço aplica os prompts, corta para a dimensão pedida e renormaliza |

Os dois geram vetores equivalentes (similaridade de cosseno 0,9998 a 0,9999 para o mesmo texto) e o mesmo
ranking de busca. Mesmo assim, ao trocar de provedor rode `docker compose run --rm app reembed`: o banco
guarda qual modelo gerou os vetores (tabela `rag_config`). Se eles não baterem, o `/health` avisa e a
ingestão se recusa a rodar, para não misturar vetores de modelos diferentes.

### Serviço da CPU (`service/`)

API HTTP própria, com imagem Docker separada (torch para CPU + sentence-transformers):

- `POST /embed` com `{"textos": [...], "tipo": "document" | "query", "dimensao": 1024}`
- `GET /health`

Na primeira subida, baixa o modelo do Hugging Face numa revisão fixa (o modelo executa código baixado de
lá, `trust_remote_code`) e guarda no volume `embedding-models`. Para usar:

```powershell
# no .env: EMBEDDING_PROVIDER=service e COMPOSE_PROFILES=embedding
docker compose up -d --build
docker compose run --rm app reembed
```

## Configuração ([config.py](config.py))

| Variável | Padrão | Descrição |
|---|---|---|
| `EMBEDDING_PROVIDER` | `ollama` | `ollama` ou `service` |
| `EMBEDDING_DIM` | `1024` | 256, 512 ou 1024 |
| `EMBEDDING_BATCH_SIZE` | `32` | Textos por requisição |
| `EMBEDDING_TIMEOUT` | `600` | Segundos (a primeira carga do modelo na GPU pode levar minutos) |
| `OLLAMA_URL` | `http://localhost:11434` | No Docker, o compose usa `http://host.docker.internal:11434` |
| `OLLAMA_EMBEDDING_MODEL` | `hf.co/MongoDB/voyage-4-nano-GGUF:Q8_0` | Modelo no Ollama |
| `OLLAMA_EMBEDDING_NUM_CTX` | `8192` | Contexto (o padrão do modelo, 32K, reservaria ~6 GB de GPU) |
| `OLLAMA_EMBEDDING_NUM_GPU` | vazio | `0` roda na CPU e deixa a GPU só para o LLM |
| `EMBEDDING_SERVICE_URL` | `http://localhost:8001` | Serviço da CPU (no compose, `http://embedding:8000`) |
