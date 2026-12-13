"""Structure-aware chunker preserving section breadcrumbs and Markdown table headers."""

from __future__ import annotations

import re
import uuid
from dataclasses import dataclass, field

from src.schemas import DocType, DocumentChunk


@dataclass(slots=True)
class RawSection:
    """Сырая логическая секция документа, извлечённая загрузчиком."""

    text: str
    doc_id: str
    source: str
    doc_type: DocType
    content_hash: str = ""
    page: int | None = None
    section_path: str = "General"
    version: str = "1.0"
    is_active: bool = True
    extra_metadata: dict[str, str] = field(default_factory=dict)


def _estimate_tokens(text: str) -> int:
    """Быстрая оценка числа токенов (~3.5 символа на токен)."""
    if not text:
        return 0
    return max(1, int(len(text) / 3.5))


def _is_markdown_table(block: str) -> bool:
    """Определяет, является ли текстовый блок Markdown-таблицей."""
    lines = [ln.strip() for ln in block.strip().splitlines() if ln.strip()]
    if len(lines) < 2:
        return False
    has_pipes = all("|" in ln for ln in lines[:2])
    has_separator = bool(re.match(r"^\|?\s*:?-{2,}:?\s*(\|\s*:?-{2,}:?\s*)+\|?$", lines[1]))
    return has_pipes and has_separator


def _split_markdown_table(table_text: str, max_chars: int) -> list[str]:
    """Делит большую таблицу по строкам, сохраняя шапку и разделитель в каждом куске."""
    lines = [ln for ln in table_text.strip().splitlines() if ln.strip()]
    if len(lines) <= 2 or len(table_text) <= max_chars:
        return [table_text.strip()]

    header_block = "\n".join(lines[:2])
    data_rows = lines[2:]
    parts: list[str] = []
    current_lines: list[str] = list(lines[:2])
    current_len = len(header_block)

    for row in data_rows:
        row_len = len(row) + 1
        if len(current_lines) > 2 and (current_len + row_len) > max_chars:
            parts.append("\n".join(current_lines))
            current_lines = list(lines[:2]) + [row]
            current_len = len(header_block) + row_len
        else:
            current_lines.append(row)
            current_len += row_len

    if len(current_lines) > 2:
        parts.append("\n".join(current_lines))

    return parts or [table_text.strip()]


def _split_into_prose_and_table_blocks(text: str) -> list[tuple[bool, str]]:
    """Разбивает секцию на последовательность текстовых блоков и Markdown-таблиц."""
    blocks: list[tuple[bool, str]] = []
    prose_buf: list[str] = []
    table_buf: list[str] = []

    def flush_prose() -> None:
        if prose_buf:
            joined = "\n".join(prose_buf).strip()
            if joined:
                blocks.append((False, joined))
            prose_buf.clear()

    def flush_table() -> None:
        if table_buf:
            joined = "\n".join(table_buf).strip()
            if joined:
                blocks.append((_is_markdown_table(joined), joined))
            table_buf.clear()

    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("|") and stripped.endswith("|"):
            flush_prose()
            table_buf.append(line)
        elif stripped == "":
            flush_table()
            prose_buf.append("")
        else:
            flush_table()
            prose_buf.append(line)

    flush_table()
    flush_prose()
    return blocks


def _split_text_recursively(text: str, max_chars: int, overlap_chars: int) -> list[str]:
    """Рекурсивно режет текст по границам абзацев, предложений и слов с перекрытием."""
    clean = text.strip()
    if not clean:
        return []
    if len(clean) <= max_chars:
        return [clean]

    paragraphs = [p.strip() for p in re.split(r"\n\s*\n+", clean) if p.strip()]
    units: list[str] = []

    for para in paragraphs:
        if len(para) <= max_chars:
            units.append(para)
        else:
            sentences = [s.strip() for s in re.split(r"(?<=[.!?…])\s+", para) if s.strip()]
            for sent in sentences:
                if len(sent) <= max_chars:
                    units.append(sent)
                else:
                    words = sent.split()
                    buf: list[str] = []
                    buf_len = 0
                    for word in words:
                        w_len = len(word) + (1 if buf else 0)
                        if buf and (buf_len + w_len) > max_chars:
                            units.append(" ".join(buf))
                            buf = [word]
                            buf_len = len(word)
                        else:
                            buf.append(word)
                            buf_len += w_len
                    if buf:
                        units.append(" ".join(buf))

    chunks: list[str] = []
    current_parts: list[str] = []
    current_len = 0

    for unit in units:
        sep_len = 2 if current_parts else 0
        if current_parts and (current_len + sep_len + len(unit)) > max_chars:
            joined = "\n\n".join(current_parts)
            chunks.append(joined)

            if overlap_chars > 0:
                tail = joined[-overlap_chars:].strip()
                space_idx = tail.find(" ")
                if 0 < space_idx < len(tail) // 2:
                    tail = tail[space_idx + 1 :].strip()
                if tail and len(tail) + 2 + len(unit) <= max_chars:
                    current_parts = [tail, unit]
                    current_len = len(tail) + 2 + len(unit)
                else:
                    current_parts = [unit]
                    current_len = len(unit)
            else:
                current_parts = [unit]
                current_len = len(unit)
        else:
            current_parts.append(unit)
            current_len += sep_len + len(unit)

    if current_parts:
        chunks.append("\n\n".join(current_parts))

    return chunks


class StructureAwareChunker:
    """Чанкер, сохраняющий иерархию разделов, таблицы и метаданные версии."""

    def __init__(
        self,
        *,
        chunk_size_tokens: int = 350,
        overlap_tokens: int = 50,
    ) -> None:
        if chunk_size_tokens < 64:
            raise ValueError("chunk_size_tokens должен быть не менее 64.")
        if overlap_tokens < 0 or overlap_tokens >= chunk_size_tokens // 2:
            raise ValueError(
                "overlap_tokens должен быть неотрицательным и меньше половины chunk_size_tokens."
            )

        self.chunk_size_tokens = chunk_size_tokens
        self.overlap_tokens = overlap_tokens
        self._max_chars = int(chunk_size_tokens * 3.5)
        self._overlap_chars = int(overlap_tokens * 3.5)

    def _build_breadcrumb(self, section: RawSection) -> str:
        page_part = f" | Стр.: {section.page}" if section.page is not None else ""
        sec_label = section.section_path or "General"
        return (
            f"[Источник: {section.source} | Раздел: {sec_label}"
            f" | Версия: {section.version}{page_part}]"
        )

    def chunk_sections(self, sections: list[RawSection]) -> list[DocumentChunk]:
        """Преобразует список сырых секций в детерминированные DocumentChunk."""
        result: list[DocumentChunk] = []
        chunk_counter = 0

        for section in sections:
            body = section.text.strip()
            if not body:
                continue

            breadcrumb = self._build_breadcrumb(section)
            usable_chars = max(120, self._max_chars - len(breadcrumb) - 2)

            raw_pieces: list[str] = []
            if len(body) <= usable_chars:
                raw_pieces = [body]
            else:
                for is_table, block in _split_into_prose_and_table_blocks(body):
                    if is_table:
                        raw_pieces.extend(_split_markdown_table(block, usable_chars))
                    else:
                        raw_pieces.extend(
                            _split_text_recursively(block, usable_chars, self._overlap_chars)
                        )

            for piece in raw_pieces:
                piece_clean = piece.strip()
                if not piece_clean:
                    continue

                chunk_id = str(
                    uuid.uuid5(
                        uuid.NAMESPACE_URL,
                        f"{section.doc_id}:{section.content_hash}:{chunk_counter}",
                    )
                )
                chunk_counter += 1

                full_text = f"{breadcrumb}\n{piece_clean}"
                result.append(
                    DocumentChunk(
                        chunk_id=chunk_id,
                        doc_id=section.doc_id,
                        content_hash=section.content_hash,
                        text=full_text,
                        source=section.source,
                        doc_type=section.doc_type,
                        page=section.page,
                        section_path=section.section_path,
                        version=section.version,
                        is_active=section.is_active,
                    )
                )

        return result


def chunk_sections(
    sections: list[RawSection],
    content_hash: str = "",
    chunk_size: int = 1200,
    chunk_overlap: int = 180,
) -> list[DocumentChunk]:
    """Convenience functional wrapper preserving backward compatibility with char sizes."""
    tokens = max(64, int(chunk_size / 3.5))
    ov_tokens = min(max(0, int(chunk_overlap / 3.5)), tokens // 2 - 1)
    normalized = [
        RawSection(
            text=s.text,
            doc_id=s.doc_id,
            source=s.source,
            doc_type=s.doc_type,
            content_hash=s.content_hash or content_hash,
            page=s.page,
            section_path=s.section_path,
            version=s.version,
            is_active=s.is_active,
            extra_metadata=s.extra_metadata,
        )
        for s in sections
    ]
    return StructureAwareChunker(
        chunk_size_tokens=tokens,
        overlap_tokens=ov_tokens,
    ).chunk_sections(normalized)
