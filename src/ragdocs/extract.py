"""Extração de texto de qualquer arquivo, convertido para Markdown.

- PDF: PyMuPDF (pymupdf4llm) com análise de layout. Lê na ordem certa mesmo com várias
  colunas, marca os títulos como Markdown (#, ##) e tira cabeçalho/rodapé de página.
  Se falhar, cai no markitdown.
- Demais formatos: markitdown (DOCX, PPTX, XLSX/XLS, HTML, CSV, JSON, XML, EPUB, ZIP,
  e-mails .msg...).
- O que nenhum dos dois reconhece é lido como texto puro (código-fonte, .log, .yaml...).
  Arquivos binários sem texto são rejeitados.
"""

from __future__ import annotations

import logging
import mimetypes
import re
from dataclasses import dataclass
from pathlib import Path

log = logging.getLogger(__name__)

_SNIFF_BYTES = 8192
_TEXT_ENCODINGS = ("utf-8-sig", "cp1252", "latin-1")
_converter = None


class ExtractionError(RuntimeError):
    """Não foi possível extrair texto do arquivo."""


@dataclass
class Extracted:
    text: str
    title: str
    mime_type: str | None


def _get_converter():
    global _converter
    if _converter is None:
        from markitdown import MarkItDown

        _converter = MarkItDown(enable_plugins=False)
    return _converter


def _read_as_text(path: Path) -> str | None:
    data = path.read_bytes()
    if b"\x00" in data[:_SNIFF_BYTES]:
        return None  # binário
    for encoding in _TEXT_ENCODINGS:
        try:
            return data.decode(encoding)
        except UnicodeDecodeError:
            continue
    return None


def normalize_text(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\x00", "")
    text = re.sub(r"[ \t]+\n", "\n", text)  # espaços no fim da linha
    text = re.sub(r"\n{3,}", "\n\n", text)  # no máximo uma linha em branco seguida
    return text.strip()


def _extract_pdf(path: Path) -> tuple[str, str | None]:
    """PDF -> Markdown na ordem de leitura (colunas, títulos), sem cabeçalho/rodapé de página."""
    import pymupdf
    import pymupdf4llm

    with pymupdf.open(path) as doc:
        title = (doc.metadata or {}).get("title")
        markdown = pymupdf4llm.to_markdown(doc, header=False, footer=False, use_ocr=False, show_progress=False)
    # Letra capitular vem marcada à parte ("<mark>T</mark> RAÇOS"): junta de volta ("TRAÇOS").
    markdown = re.sub(r"<mark>(\w)</mark>\s*", r"\1", markdown)
    markdown = re.sub(r"</?mark>", "", markdown)
    return markdown, title


def _extract_markitdown(path: Path) -> tuple[str, str | None]:
    result = _get_converter().convert(str(path))
    return getattr(result, "markdown", None) or result.text_content or "", result.title


def extract(path: Path) -> Extracted:
    """Converte o arquivo em Markdown. Levanta ExtractionError se não houver como ler."""
    mime_type = mimetypes.guess_type(path.name)[0]
    text, title = "", None
    if path.suffix.lower() == ".pdf":
        try:
            text, title = _extract_pdf(path)
        except Exception as exc:
            log.warning("PyMuPDF não leu %s (%s); usando o markitdown.", path.name, exc)
    if not text.strip():
        try:
            text, title = _extract_markitdown(path)
        except Exception as exc:  # formato não suportado ou falha de conversão
            text = _read_as_text(path)
            if text is None:
                raise ExtractionError(
                    f"formato não suportado ou arquivo corrompido ({exc.__class__.__name__}: {exc})"
                ) from exc
            log.debug("markitdown não converteu %s; lido como texto puro.", path.name)
    title = (title or "").strip() or path.stem
    return Extracted(text=normalize_text(text), title=title, mime_type=mime_type)
