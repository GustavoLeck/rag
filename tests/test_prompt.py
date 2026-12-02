"""Testes do prompt de sistema genérico (qualquer assunto) e do catálogo da base."""

from ragdocs.agent import EMPTY_CATALOG, TOOL_NAME, build_system_prompt, format_catalog


def _row(title, source="arquivo.pdf"):
    return {"title": title, "source": source}


def test_catalog_lists_one_document_per_line():
    rows = [_row("Contrato de Locação"), _row("Política de Férias")]
    assert format_catalog(rows, max_docs=40).splitlines() == ["- Contrato de Locação", "- Política de Férias"]


def test_catalog_limits_titles_and_uses_source_without_title():
    rows = [_row(f"Doc {i}") for i in range(5)]
    assert format_catalog(rows, max_docs=3).splitlines() == ["- Doc 0", "- Doc 1", "- Doc 2", "- e mais 2 documento(s)"]
    assert format_catalog([_row(None, "sem-titulo.txt")], max_docs=3) == "- sem-titulo.txt"


def test_empty_catalog():
    assert format_catalog([], max_docs=40) == EMPTY_CATALOG


def test_prompt_is_generic_and_lists_material():
    prompt = build_system_prompt("- Política de Férias")
    assert TOOL_NAME in prompt
    assert "qualquer tema" in prompt
    assert "Política de Férias" in prompt
    for termo in ("suporte", "software", "chamado", "coleção"):
        assert termo not in prompt.lower()
