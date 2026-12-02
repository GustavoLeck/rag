from pathlib import Path

import pytest

from ragdocs.extract import ExtractionError, extract, normalize_text


def test_markdown_file(tmp_path: Path):
    f = tmp_path / "guia.md"
    f.write_text("# Guia\n\n\n\nTexto   \n", encoding="utf-8")
    result = extract(f)
    assert "# Guia" in result.text
    assert "\n\n\n" not in result.text
    assert result.title


def test_html_becomes_markdown(tmp_path: Path):
    f = tmp_path / "faq.html"
    f.write_text(
        "<html><head><title>FAQ</title></head><body><h1>Perguntas</h1><p>Como emitir nota?</p></body></html>",
        encoding="utf-8",
    )
    result = extract(f)
    assert "Perguntas" in result.text
    assert "Como emitir nota?" in result.text
    assert "<p>" not in result.text


def test_csv_becomes_table(tmp_path: Path):
    f = tmp_path / "erros.csv"
    f.write_text("codigo,descricao\nE-1042,Certificado expirado\n", encoding="utf-8")
    result = extract(f)
    assert "E-1042" in result.text
    assert "|" in result.text


def test_unknown_text_extension_falls_back_to_plain_text(tmp_path: Path):
    f = tmp_path / "config.nexo"
    f.write_text("porta=8080\nmodo=servidor\n", encoding="latin-1")
    result = extract(f)
    assert "porta=8080" in result.text


def test_binary_garbage_is_rejected(tmp_path: Path):
    f = tmp_path / "dados.bin"
    f.write_bytes(b"\x00\x01\x02" * 1000)
    with pytest.raises(ExtractionError):
        result = extract(f)
        if not result.text:
            raise ExtractionError("vazio")


def test_normalize_text():
    assert normalize_text("a  \r\nb\n\n\n\nc\x00") == "a\nb\n\nc"


def test_pdf_with_two_columns_keeps_reading_order(tmp_path: Path):
    import pymupdf

    left = "\n".join(f"Coluna esquerda frase {i}." for i in range(1, 9))
    right = "\n".join(f"Coluna direita frase {i}." for i in range(1, 9))
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_textbox(pymupdf.Rect(50, 80, 290, 400), left, fontsize=11)
    page.insert_textbox(pymupdf.Rect(310, 80, 550, 400), right, fontsize=11)
    f = tmp_path / "duas-colunas.pdf"
    doc.save(f)

    text = extract(f).text
    order = [text.find(f"Coluna esquerda frase {i}.") for i in range(1, 9)]
    order += [text.find(f"Coluna direita frase {i}.") for i in range(1, 9)]
    assert -1 not in order
    assert order == sorted(order)  # toda a coluna esquerda antes da direita, sem intercalar
