from ragdocs.chunking import chunk_markdown

DOC = """# Manual do NexoERP

Introdução curta ao sistema.

## Instalação

### Requisitos

O servidor precisa de 8 GB de RAM e PostgreSQL 15 ou superior.

### Passo a passo

1. Baixe o instalador.
2. Execute como administrador.

```bash
nexo-setup --modo servidor
nexo-setup --verificar
```

## Erros comuns

| Código | Descrição |
|---|---|
| E-1042 | Certificado digital expirado |
| E-2001 | Falha de conexão com a SEFAZ |
"""


def test_heading_path_is_tracked():
    chunks = chunk_markdown(DOC, chunk_size=200, overlap=0, min_size=0)
    headings = [c.heading for c in chunks]
    assert "Manual do NexoERP > Instalação > Requisitos" in headings
    assert any(h and h.endswith("Erros comuns") for h in headings)


def test_code_block_stays_whole_when_it_fits():
    chunks = chunk_markdown(DOC, chunk_size=400, overlap=0)
    code_chunks = [c for c in chunks if "nexo-setup --modo servidor" in c.content]
    assert len(code_chunks) == 1
    assert "nexo-setup --verificar" in code_chunks[0].content


def test_small_document_becomes_single_chunk():
    chunks = chunk_markdown(DOC, chunk_size=5000)
    assert len(chunks) == 1
    assert chunks[0].index == 0
    assert "E-2001" in chunks[0].content


def test_chunks_respect_size():
    text = "\n\n".join(f"Parágrafo {i}. " + "palavra " * 60 for i in range(40))
    chunks = chunk_markdown(text, chunk_size=500, overlap=100)
    assert len(chunks) > 5
    assert all(len(c.content) <= 500 for c in chunks)
    assert [c.index for c in chunks] == list(range(len(chunks)))


def test_overlap_repeats_end_of_previous_chunk():
    paragraphs = [f"Frase número {i} com algum conteúdo relevante." for i in range(30)]
    chunks = chunk_markdown("\n\n".join(paragraphs), chunk_size=300, overlap=80)
    assert len(chunks) > 1
    last_paragraph_of_first = chunks[0].content.split("\n\n")[-1]
    assert chunks[1].content.startswith(last_paragraph_of_first)


def test_big_table_repeats_header():
    rows = "\n".join(f"| E-{i:04d} | Descrição do erro número {i} |" for i in range(200))
    table = "| Código | Descrição |\n|---|---|\n" + rows
    chunks = chunk_markdown(table, chunk_size=600, overlap=0)
    assert len(chunks) > 1
    for chunk in chunks:
        assert chunk.content.startswith("| Código | Descrição |\n|---|---|")
        assert len(chunk.content) <= 600


def test_huge_paragraph_is_split_by_sentences():
    text = " ".join(f"Esta é a frase {i} do parágrafo gigante." for i in range(300))
    chunks = chunk_markdown(text, chunk_size=400, overlap=0)
    assert len(chunks) > 10
    assert all(len(c.content) <= 400 for c in chunks)
    assert chunks[0].content.startswith("Esta é a frase 0")


def test_empty_text_has_no_chunks():
    assert chunk_markdown("   \n\n  ") == []


def test_heading_path_has_no_emphasis_markup():
    chunks = chunk_markdown("# **LIVRO**\n\n## **CLASSES** _BÁSICAS_\n\nTexto da seção.", chunk_size=500, min_size=0)
    assert chunks[-1].heading == "LIVRO > CLASSES BÁSICAS"
