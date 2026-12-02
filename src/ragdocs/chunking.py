"""Divide Markdown em trechos (chunks) para indexação.

Regras:
- respeita a estrutura: cada trecho guarda o caminho de títulos ("Instalação > Requisitos");
  um novo título começa um novo trecho quando o atual já tem tamanho razoável;
- parágrafos, listas e blocos de código não são quebrados no meio quando cabem no trecho;
- tabelas grandes são divididas por linhas, repetindo o cabeçalho em cada parte;
- textos grandes demais são divididos por frases (e, em último caso, por palavras);
- trechos consecutivos da mesma seção compartilham uma sobreposição (overlap).
"""

from __future__ import annotations

import re
from dataclasses import dataclass

_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")
_FENCE_RE = re.compile(r"^\s*(```|~~~)")
_TABLE_SEP_RE = re.compile(r"^\s*\|?\s*:?-{2,}:?\s*(\|\s*:?-{2,}:?\s*)*\|?\s*$")
_SENTENCE_RE = re.compile(r"(?<=[.!?;:])\s+|\n+")


@dataclass(frozen=True)
class Chunk:
    index: int
    heading: str | None
    content: str


@dataclass
class _Block:
    text: str
    path: tuple[str, ...]
    kind: str = "text"  # text | heading | table | code


def _is_table_line(line: str) -> bool:
    return line.lstrip().startswith("|")


def _parse_blocks(markdown: str) -> list[_Block]:
    blocks: list[_Block] = []
    path: list[tuple[int, str]] = []
    buf: list[str] = []
    buf_kind = "text"
    in_fence = False

    def current_path() -> tuple[str, ...]:
        return tuple(title for _, title in path)

    def flush() -> None:
        nonlocal buf_kind
        text = "\n".join(buf).strip("\n")
        if text.strip():
            blocks.append(_Block(text, current_path(), buf_kind))
        buf.clear()
        buf_kind = "text"

    for line in markdown.split("\n"):
        if in_fence:
            buf.append(line)
            if _FENCE_RE.match(line):
                in_fence = False
                flush()
            continue
        if _FENCE_RE.match(line):
            flush()
            buf.append(line)
            buf_kind = "code"
            in_fence = True
            continue
        heading = _HEADING_RE.match(line)
        if heading:
            flush()
            level = len(heading.group(1))
            # sem marcação de ênfase no caminho de títulos ("**CLASSES**" -> "CLASSES")
            title = re.sub(r"\s+", " ", re.sub(r"[*_`]+", "", heading.group(2))).strip()
            while path and path[-1][0] >= level:
                path.pop()
            path.append((level, title))
            blocks.append(_Block(line.strip(), current_path(), "heading"))
            continue
        if not line.strip():
            flush()
            continue
        is_table = _is_table_line(line)
        if buf and is_table != (buf_kind == "table"):
            flush()
        if not buf:
            buf_kind = "table" if is_table else "text"
        buf.append(line)
    flush()
    return blocks


def _hard_split(text: str, size: int) -> list[str]:
    """Divide por palavras; só corta uma palavra se ela sozinha exceder o tamanho."""
    parts: list[str] = []
    current = ""
    for word in text.split(" "):
        while len(word) > size:
            if current:
                parts.append(current)
                current = ""
            parts.append(word[:size])
            word = word[size:]
        candidate = f"{current} {word}" if current else word
        if len(candidate) > size:
            parts.append(current)
            current = word
        else:
            current = candidate
    if current.strip():
        parts.append(current)
    return [p for p in parts if p.strip()]


def _pack(units: list[str], size: int, joiner: str, prefix: str = "", suffix: str = "") -> list[str]:
    """Agrupa unidades em partes de até `size` caracteres (contando prefixo/sufixo)."""
    budget = max(size - len(prefix) - len(suffix), 1)
    parts: list[str] = []
    current: list[str] = []
    length = 0
    for unit in units:
        pieces = [unit] if len(unit) <= budget else _hard_split(unit, budget)
        for piece in pieces:
            extra = len(piece) + (len(joiner) if current else 0)
            if current and length + extra > budget:
                parts.append(prefix + joiner.join(current) + suffix)
                current, length = [], 0
                extra = len(piece)
            current.append(piece)
            length += extra
    if current:
        parts.append(prefix + joiner.join(current) + suffix)
    return parts


def _split_block(block: _Block, size: int) -> list[_Block]:
    lines = block.text.split("\n")
    if block.kind == "table" and len(lines) > 2 and _TABLE_SEP_RE.match(lines[1]):
        header = "\n".join(lines[:2]) + "\n"
        texts = _pack(lines[2:], size, "\n", prefix=header)
    elif block.kind == "code" and len(lines) > 2:
        opener = lines[0] + "\n"
        closer = "\n" + lines[-1] if _FENCE_RE.match(lines[-1]) else ""
        body = lines[1:-1] if closer else lines[1:]
        texts = _pack(body, size, "\n", prefix=opener, suffix=closer or "\n```")
    elif block.kind == "table":
        texts = _pack(lines, size, "\n")
    else:
        sentences = [s for s in _SENTENCE_RE.split(block.text) if s.strip()]
        texts = _pack(sentences, size, " ")
    return [_Block(t, block.path, block.kind) for t in texts]


def _overlap_tail(blocks: list[_Block], overlap: int) -> list[_Block]:
    """Últimos blocos de texto do trecho anterior, até `overlap` caracteres."""
    if overlap <= 0:
        return []
    tail: list[_Block] = []
    total = 0
    for block in reversed(blocks):
        if block.kind != "text":
            break
        if total + len(block.text) <= overlap:
            tail.insert(0, block)
            total += len(block.text) + 2
            continue
        if not tail:  # bloco grande: aproveita o final dele, começando numa palavra
            snippet = block.text[-overlap:]
            space = snippet.find(" ")
            snippet = snippet[space + 1 :] if 0 <= space < len(snippet) - 1 else snippet
            tail.insert(0, _Block(snippet, block.path, "text"))
        break
    return tail


def chunk_markdown(
    text: str, chunk_size: int = 1500, overlap: int = 200, min_size: int | None = None
) -> list[Chunk]:
    """Divide o Markdown em trechos de até `chunk_size` caracteres."""
    if chunk_size < 100:
        raise ValueError("chunk_size deve ser >= 100")
    overlap = max(0, min(overlap, chunk_size // 2))
    min_size = chunk_size // 4 if min_size is None else min_size

    pieces: list[_Block] = []
    for block in _parse_blocks(text):
        pieces.extend(_split_block(block, chunk_size) if len(block.text) > chunk_size else [block])

    chunks: list[Chunk] = []
    current: list[_Block] = []
    length = 0

    def emit() -> None:
        if not current or all(b.kind == "heading" for b in current):
            return
        content = "\n\n".join(b.text for b in current).strip()
        path = next((b.path for b in current if b.kind != "heading"), current[0].path)
        chunks.append(Chunk(len(chunks), " > ".join(path) or None, content))

    for piece in pieces:
        added = len(piece.text) + (2 if current else 0)
        if piece.kind == "heading" and length >= min_size:
            emit()
            current, length = [], 0
        elif current and length + added > chunk_size:
            emit()
            tail = _overlap_tail(current, overlap)
            tail_len = sum(len(b.text) for b in tail) + 2 * max(len(tail) - 1, 0)
            if tail and tail[-1].path == piece.path and tail_len + 2 + len(piece.text) <= chunk_size:
                current, length = tail, tail_len
            else:
                current, length = [], 0
        current.append(piece)
        length += len(piece.text) + (2 if len(current) > 1 else 0)
    emit()
    return chunks
