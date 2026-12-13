"""Document loaders for PDF, Markdown, TXT, and SSRF-guarded Web URLs."""

from __future__ import annotations

import hashlib
import ipaddress
import re
import socket
from pathlib import Path
from typing import Any
from urllib.parse import urljoin, urlparse

import httpx
import pymupdf
import trafilatura
import yaml
from bs4 import BeautifulSoup

from src.ingestion.chunker import RawSection


class UnsafeURLError(ValueError):
    """Исключение при попытке обращения к запрещённому адресу (SSRF)."""


class DocumentLoadError(RuntimeError):
    """Ошибка чтения или извлечения текста из источника."""


_FRONTMATTER_RE = re.compile(r"\A---\s*\r?\n(.*?)\r?\n---\s*(?:\r?\n|\Z)", re.DOTALL)
_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$")
_ALLOWED_SCHEMES = frozenset({"http", "https"})


def compute_sha256(data: bytes | str) -> str:
    """Compute deterministic SHA-256 hex digest."""
    raw = data.encode("utf-8") if isinstance(data, str) else data
    return hashlib.sha256(raw).hexdigest()


def canonical_doc_id(source_name: str, explicit_id: str | None = None) -> str:
    """Build canonical document identifier from explicit frontmatter or filename/URL."""
    raw = explicit_id or Path(source_name).stem or source_name
    slug = re.sub(r"[^a-zA-Z0-9а-яА-ЯёЁ_-]+", "_", raw).strip("_").lower()
    return slug[:80] or compute_sha256(source_name)[:16]


def _is_forbidden_ip(ip_str: str) -> bool:
    """Block private, loopback, link-local (metadata), multicast, reserved, and unspecified IPs."""
    clean_ip = ip_str.split("%", 1)[0]
    ip = ipaddress.ip_address(clean_ip)
    return (
        ip.is_private
        or ip.is_loopback
        or ip.is_link_local
        or ip.is_multicast
        or ip.is_reserved
        or ip.is_unspecified
    )


def validate_public_url(url: str) -> None:
    """Validate URL scheme and resolve DNS checking all IPv4/IPv6 addresses."""
    parsed = urlparse(url)
    if parsed.scheme.lower() not in _ALLOWED_SCHEMES:
        raise UnsafeURLError(f"Недопустимая схема URL: {parsed.scheme!r}. Разрешены http/https.")
    if not parsed.hostname:
        raise UnsafeURLError("URL не содержит имени хоста.")

    host = parsed.hostname.strip().lower()
    if host in {"localhost", "localhost.localdomain"}:
        raise UnsafeURLError("Обращение к localhost запрещено.")

    try:
        if _is_forbidden_ip(host):
            raise UnsafeURLError(f"Запрещённый IP-адрес: {host}")
        return
    except ValueError:
        pass

    try:
        port = parsed.port or (443 if parsed.scheme.lower() == "https" else 80)
        addr_info = socket.getaddrinfo(host, port)
    except socket.gaierror as exc:
        raise DocumentLoadError(f"Не удалось разрешить DNS для {host}") from exc

    resolved_ips = {info[4][0] for info in addr_info if info[4]}
    if not resolved_ips:
        raise DocumentLoadError(f"DNS не вернул IP-адресов для {host}")

    for ip_str in resolved_ips:
        if _is_forbidden_ip(ip_str):
            raise UnsafeURLError(f"Хост {host} указывает на запрещённый IP-адрес.")


def _clean_pdf_page_text(raw_text: str) -> str:
    """Remove soft word-break hyphens and collapse extra blank lines on a PDF page."""
    text = re.sub(r"(\w)-\r?\n(\w)", r"\1\2", raw_text.replace("\r\n", "\n"))
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _parse_markdown_frontmatter(raw_text: str) -> tuple[dict[str, Any], str]:
    """Extract YAML frontmatter (if present) and return (metadata, body)."""
    match = _FRONTMATTER_RE.match(raw_text)
    if not match:
        return {}, raw_text

    fm_raw = match.group(1)
    body = raw_text[match.end() :]
    try:
        parsed = yaml.safe_load(fm_raw)
        meta = parsed if isinstance(parsed, dict) else {}
    except yaml.YAMLError:
        meta = {}
    return meta, body


def _split_markdown_by_headings(body: str) -> list[tuple[str, str]]:
    """Split Markdown into sections preserving heading hierarchy (ignores code fences)."""
    sections: list[tuple[str, str]] = []
    heading_stack: list[tuple[int, str]] = []
    buffer: list[str] = []
    in_code_fence = False

    def _current_path() -> str:
        return " > ".join(title for _, title in heading_stack) if heading_stack else "General"

    def _flush() -> None:
        text = "\n".join(buffer).strip()
        if text:
            sections.append((_current_path(), text))
        buffer.clear()

    for line in body.splitlines():
        stripped = line.strip()
        if stripped.startswith("```") or stripped.startswith("~~~"):
            in_code_fence = not in_code_fence
            buffer.append(line)
            continue

        if not in_code_fence:
            heading_match = _HEADING_RE.match(line)
            if heading_match:
                _flush()
                level = len(heading_match.group(1))
                title = heading_match.group(2).strip()
                while heading_stack and heading_stack[-1][0] >= level:
                    heading_stack.pop()
                heading_stack.append((level, title))
                continue

        buffer.append(line)

    _flush()
    return sections


def load_markdown(
    content: str | Path,
    source_name: str | None = None,
    doc_id_override: str | None = None,
    version_override: str | None = None,
    is_active_override: bool | None = None,
) -> tuple[str, str, list[RawSection]]:
    """Parse Markdown into heading-aware RawSections preserving hierarchy and frontmatter."""
    if isinstance(content, Path):
        raw_bytes = content.read_bytes()
        raw_text = raw_bytes.decode("utf-8", errors="replace")
        source = source_name or content.name
    else:
        raw_bytes = content.encode("utf-8")
        raw_text = content
        source = source_name or "document.md"

    content_hash = compute_sha256(raw_bytes)
    fm, body = _parse_markdown_frontmatter(raw_text)

    effective_doc_id = canonical_doc_id(
        source,
        doc_id_override or (str(fm["doc_id"]) if fm.get("doc_id") else None),
    )
    effective_version = str(version_override or fm.get("version") or "1.0")
    if is_active_override is not None:
        effective_active = is_active_override
    elif "is_active" in fm:
        val = fm["is_active"]
        effective_active = (
            val.lower() in {"true", "1", "yes"} if isinstance(val, str) else bool(val)
        )
    else:
        effective_active = True

    parsed_sections = _split_markdown_by_headings(body)
    sections = [
        RawSection(
            text=sec_text,
            doc_id=effective_doc_id,
            source=source,
            doc_type="md",
            content_hash=content_hash,
            section_path=sec_path,
            version=effective_version,
            is_active=effective_active,
        )
        for sec_path, sec_text in parsed_sections
    ]
    return effective_doc_id, content_hash, sections


def load_pdf(
    source: bytes | Path,
    source_name: str | None = None,
    doc_id_override: str | None = None,
    version: str = "1.0",
    is_active: bool = True,
) -> tuple[str, str, list[RawSection]]:
    """Extract PDF text page-by-page preserving page numbers."""
    if isinstance(source, Path):
        raw_bytes = source.read_bytes()
        name = source_name or source.name
    else:
        raw_bytes = source
        name = source_name or "document.pdf"

    content_hash = compute_sha256(raw_bytes)
    effective_doc_id = canonical_doc_id(name, doc_id_override)
    sections: list[RawSection] = []

    with pymupdf.open(stream=raw_bytes, filetype="pdf") as pdf:
        for page_idx, page in enumerate(pdf, start=1):
            page_text = _clean_pdf_page_text(page.get_text("text"))
            if not page_text:
                continue
            sections.append(
                RawSection(
                    text=page_text,
                    doc_id=effective_doc_id,
                    source=name,
                    doc_type="pdf",
                    content_hash=content_hash,
                    page=page_idx,
                    section_path=f"Стр. {page_idx}",
                    version=version,
                    is_active=is_active,
                )
            )

    return effective_doc_id, content_hash, sections


def load_txt(
    content: str | Path,
    source_name: str | None = None,
    doc_id_override: str | None = None,
    version: str = "1.0",
    is_active: bool = True,
) -> tuple[str, str, list[RawSection]]:
    """Load plain text file into a RawSection."""
    if isinstance(content, Path):
        raw_bytes = content.read_bytes()
        text = raw_bytes.decode("utf-8", errors="replace")
        name = source_name or content.name
    else:
        raw_bytes = content.encode("utf-8")
        text = content
        name = source_name or "document.txt"

    content_hash = compute_sha256(raw_bytes)
    effective_doc_id = canonical_doc_id(name, doc_id_override)
    cleaned = re.sub(r"\n{3,}", "\n\n", text.replace("\r\n", "\n")).strip()
    sections = (
        [
            RawSection(
                text=cleaned,
                doc_id=effective_doc_id,
                source=name,
                doc_type="txt",
                content_hash=content_hash,
                version=version,
                is_active=is_active,
            )
        ]
        if cleaned
        else []
    )
    return effective_doc_id, content_hash, sections


class UnifiedDocumentLoader:
    """
    Загрузчик PDF, Markdown, TXT и веб-страниц (реализует DocumentLoader).
    Для URL применяет SSRF-проверку на каждом шаге редиректа и лимит размера тела.
    """

    def __init__(
        self,
        *,
        url_timeout_sec: float = 15.0,
        max_url_bytes: int = 10 * 1024 * 1024,
        max_redirects: int = 5,
    ) -> None:
        self._url_timeout_sec = url_timeout_sec
        self._max_url_bytes = max_url_bytes
        self._max_redirects = max_redirects

    def load(
        self,
        source: str,
        *,
        doc_id: str | None = None,
        version: str | None = None,
        is_active: bool | None = None,
    ) -> tuple[str, list[RawSection]]:
        """Определяет тип источника (URL / PDF / Markdown / TXT) и извлекает RawSection."""
        source_clean = source.strip()
        if source_clean.startswith(("http://", "https://")):
            return self._load_url(
                source_clean,
                doc_id=doc_id,
                version=version or "1.0",
                is_active=True if is_active is None else is_active,
            )

        path = Path(source_clean)
        if not path.exists() or not path.is_file():
            raise DocumentLoadError(f"Файл не найден: {source_clean}")

        ext = path.suffix.lower()
        if ext == ".pdf":
            _, content_hash, sections = load_pdf(
                path,
                doc_id_override=doc_id,
                version=version or "1.0",
                is_active=True if is_active is None else is_active,
            )
            if not sections:
                raise DocumentLoadError(f"Не удалось извлечь текст из PDF: {path.name}")
            return content_hash, sections

        if ext in {".md", ".markdown"}:
            _, content_hash, sections = load_markdown(
                path,
                doc_id_override=doc_id,
                version_override=version,
                is_active_override=is_active,
            )
            if not sections:
                raise DocumentLoadError(f"Markdown-файл не содержит текста: {path.name}")
            return content_hash, sections

        if ext == ".txt":
            _, content_hash, sections = load_txt(
                path,
                doc_id_override=doc_id,
                version=version or "1.0",
                is_active=True if is_active is None else is_active,
            )
            if not sections:
                raise DocumentLoadError(f"TXT-файл не содержит текста: {path.name}")
            return content_hash, sections

        raise DocumentLoadError(f"Неподдерживаемый формат файла: {ext}")

    def _fetch_url_safe(self, start_url: str) -> tuple[str, bytes]:
        """Execute HTTP GET with manual redirect loop and SSRF validation on every hop."""
        current_url = start_url
        timeout = httpx.Timeout(connect=5.0, read=self._url_timeout_sec, write=5.0, pool=5.0)

        with httpx.Client(
            timeout=timeout,
            follow_redirects=False,
            headers={"User-Agent": "HybridRAGAssistant/1.0"},
        ) as client:
            for _ in range(self._max_redirects + 1):
                validate_public_url(current_url)

                with client.stream("GET", current_url) as resp:
                    if resp.status_code in {301, 302, 303, 307, 308}:
                        location = resp.headers.get("location")
                        if not location:
                            raise DocumentLoadError("Редирект без заголовка Location.")
                        current_url = urljoin(current_url, location)
                        continue

                    resp.raise_for_status()

                    chunks: list[bytes] = []
                    total_bytes = 0
                    for chunk in resp.iter_bytes():
                        total_bytes += len(chunk)
                        if total_bytes > self._max_url_bytes:
                            raise DocumentLoadError(
                                f"Размер ответа превышает лимит ({self._max_url_bytes} байт)."
                            )
                        chunks.append(chunk)
                    return current_url, b"".join(chunks)

        raise DocumentLoadError(f"Превышено максимальное число редиректов ({self._max_redirects}).")

    def _load_url(
        self,
        url: str,
        *,
        doc_id: str | None,
        version: str,
        is_active: bool,
    ) -> tuple[str, list[RawSection]]:
        final_url, raw_html_bytes = self._fetch_url_safe(url)
        html_text = raw_html_bytes.decode("utf-8", errors="replace")

        extracted = trafilatura.extract(
            html_text,
            include_tables=True,
            include_formatting=True,
            output_format="markdown",
        )
        if not extracted or not extracted.strip():
            soup = BeautifulSoup(html_text, "html.parser")
            for tag in soup(["script", "style", "nav", "footer", "header"]):
                tag.decompose()
            extracted = soup.get_text(separator="\n")

        if not extracted or not extracted.strip():
            raise DocumentLoadError(f"Не удалось извлечь основной текст со страницы: {final_url}")

        content_hash = compute_sha256(extracted.encode("utf-8"))
        effective_doc_id = canonical_doc_id(
            final_url, doc_id or f"url_{compute_sha256(final_url)[:12]}"
        )
        parsed_sections = _split_markdown_by_headings(extracted)
        sections = [
            RawSection(
                text=sec_text,
                doc_id=effective_doc_id,
                source=final_url,
                doc_type="url",
                content_hash=content_hash,
                section_path=sec_path,
                version=version,
                is_active=is_active,
            )
            for sec_path, sec_text in parsed_sections
        ]
        return content_hash, sections
