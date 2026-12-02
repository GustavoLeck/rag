"""Testes do prompt de sistema genérico (qualquer assunto) e do catálogo da base."""

from ragdocs.agent import EMPTY_CATALOG, TOOL_NAME, build_system_prompt, format_catalog


def _row(collection, title, source="arquivo.pdf"):
    return {"collection": collection, "title": title, "source": source}


def test_catalog_groups_by_collection():
    rows = [_row("juridico", "Contrato de Locação"), _row("juridico", "Código Civil — trechos"),
            _row("rh", "Política de Férias")]
    catalog = format_catalog(rows, max_docs=40)
    assert catalog.splitlines() == [
        '- Coleção "juridico" (2 documento(s)): Contrato de Locação; Código Civil — trechos',
        '- Coleção "rh" (1 documento(s)): Política de Férias',
    ]


def test_catalog_limits_titles_and_uses_source_without_title():
    rows = [_row("c", f"Doc {i}") for i in range(5)] + [_row("c", None, "sem-titulo.txt")]
    catalog = format_catalog(rows, max_docs=3)
    assert catalog == '- Coleção "c" (6 documento(s)): Doc 0; Doc 1; Doc 2; e mais 3'
    assert "sem-titulo.txt" in format_catalog([_row("c", None, "sem-titulo.txt")], max_docs=3)


def test_empty_catalog():
    assert format_catalog([], max_docs=40) == EMPTY_CATALOG


def test_prompt_is_generic_and_lists_material():
    prompt = build_system_prompt('- Coleção "rh" (1 documento(s)): Política de Férias')
    assert TOOL_NAME in prompt
    assert "qualquer tema" in prompt
    assert "Política de Férias" in prompt
    for termo in ("suporte", "software", "chamado"):
        assert termo not in prompt.lower()
