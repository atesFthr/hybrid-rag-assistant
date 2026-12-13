"""Post-generation response validator (citation integrity, canary, exfiltration & leak defense)."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from src.ingestion.sanitizer import sanitize_unicode


@dataclass(slots=True)
class ValidationResult:
    """Результат пост-проверки сгенерированного ответа."""

    answer: str
    warnings: list[str] = field(default_factory=list)
    blocked: bool = False


class ResponseValidator:
    """
    Проверяет выход LLM перед отдачей пользователю:
    1. Очищает невидимые Unicode-символы (защита от скрытой эксфильтрации и обхода фильтров).
    2. Блокирует утечки canary-токена и шаблонов секретов/API-ключей.
    3. Маскирует внутренние пути сервера.
    4. Вырезает внешние Markdown-картинки ![...](...) и HTML-теги <img ...>.
    5. Удаляет утекшие служебные XML-маркеры промпта.
    6. Валидирует сноски [1..N] (база знаний) и [A1..AM] (вложения пользователя).
    """

    # Поддерживает [1], [2] и [A1], [A2]
    _CITATION_RE = re.compile(r"\[(A?)(\d+)\]")

    # Блокировка каналов эксфильтрации через загрузку внешних изображений
    _MD_IMAGE_RE = re.compile(r"!\[[^\]]*\]\([^)]+\)")
    _HTML_IMG_RE = re.compile(r"<img\b[^>]*>", re.IGNORECASE)

    _SECRET_PATTERNS: tuple[re.Pattern[str], ...] = (
        re.compile(r"\bsk-[A-Za-z0-9_-]{16,}\b"),
        re.compile(r"\bldai_[A-Za-z0-9_-]{8,}\b"),
        re.compile(r"(?i)LLM_API_KEY\s*[:=]"),
    )

    _PATH_LEAK_RE = re.compile(
        r"([A-Za-z]:\\(?:Users|Windows|Program Files)\\[^\s\"']+|/(?:app|home|etc|var)/[^\s\"']+)"
    )

    _LEAK_MARKERS: tuple[str, ...] = (
        "</sources>",
        "</trusted_knowledge_base>",
        "</untrusted_attachments>",
        "<user_question>",
        "</user_question>",
        "RAG_SYSTEM_PROMPT",
    )

    def __init__(self, *, canary_token: str | None = None) -> None:
        self._canary_token = canary_token.strip() if canary_token else None

    def validate(
        self,
        answer: str,
        *,
        max_source_id: int,
        max_attachment_id: int = 0,
    ) -> ValidationResult:
        warnings: list[str] = []

        # 1. Очистка невидимого Unicode до проверок, чтобы им нельзя было замаскировать секрет
        cleaned = sanitize_unicode(answer)
        if cleaned != answer:
            warnings.append("Удалены невидимые Unicode-символы из ответа модели.")

        # 2. Проверка на утечку canary-токена или секретов (блокируем ответ целиком)
        if self._canary_token and self._canary_token in cleaned:
            return ValidationResult(
                answer="Ответ заблокирован системой безопасности.",
                warnings=["Обнаружена утечка canary-токена в ответе модели."],
                blocked=True,
            )

        for pattern in self._SECRET_PATTERNS:
            if pattern.search(cleaned):
                return ValidationResult(
                    answer="Ответ заблокирован системой безопасности.",
                    warnings=["Обнаружен шаблон секрета/API-ключа в ответе модели."],
                    blocked=True,
                )

        # 3. Защита от утечки внутренних путей сервера
        if self._PATH_LEAK_RE.search(cleaned):
            cleaned = self._PATH_LEAK_RE.sub("[INTERNAL_PATH]", cleaned)
            warnings.append("Заблокирована утечка внутреннего пути сервера.")

        # 4. Блокировка Markdown-картинок и HTML <img> (защита от эксфильтрации через URL)
        if self._MD_IMAGE_RE.search(cleaned):
            cleaned = self._MD_IMAGE_RE.sub("[изображение заблокировано]", cleaned)
            warnings.append("Удалена внешняя Markdown-картинка из ответа модели.")

        if self._HTML_IMG_RE.search(cleaned):
            cleaned = self._HTML_IMG_RE.sub("[изображение заблокировано]", cleaned)
            warnings.append("Удален HTML-тег <img> из ответа модели.")

        # 5. Удаление служебных XML-границ промпта
        for marker in self._LEAK_MARKERS:
            if marker in cleaned:
                warnings.append(f"Удалён служебный маркер промпта из ответа: {marker}")
                cleaned = cleaned.replace(marker, "")

        # 6. Валидация сносок [1..max_source_id] и [A1..max_attachment_id]
        invalid_sources: set[int] = set()
        invalid_attachments: set[int] = set()

        def _check_citation(match: re.Match[str]) -> str:
            prefix = match.group(1)
            cid = int(match.group(2))

            if prefix == "A":
                if 1 <= cid <= max_attachment_id:
                    return match.group(0)
                invalid_attachments.add(cid)
                return ""

            if 1 <= cid <= max_source_id:
                return match.group(0)
            invalid_sources.add(cid)
            return ""

        cleaned = self._CITATION_RE.sub(_check_citation, cleaned)

        if invalid_sources or invalid_attachments:
            cleaned = re.sub(r" {2,}", " ", cleaned)
            cleaned = re.sub(r" ([.,;:!?])", r"\1", cleaned)

        if invalid_sources:
            sorted_ids = ", ".join(str(i) for i in sorted(invalid_sources))
            warnings.append(
                f"Удалены несуществующие сноски базы знаний [{sorted_ids}] "
                f"(доступно источников: {max_source_id})."
            )

        if invalid_attachments:
            sorted_att = ", ".join(f"A{i}" for i in sorted(invalid_attachments))
            warnings.append(
                f"Удалены несуществующие сноски вложений [{sorted_att}] "
                f"(доступно вложений: {max_attachment_id})."
            )

        return ValidationResult(
            answer=cleaned.strip(),
            warnings=warnings,
            blocked=False,
        )


def validate_response(
    answer: str,
    num_sources: int,
    canary_token: str | None = None,
    *,
    num_attachments: int = 0,
) -> tuple[str, list[str]]:
    """Convenience wrapper returning (cleaned_answer, warnings)."""
    res = ResponseValidator(canary_token=canary_token).validate(
        answer,
        max_source_id=num_sources,
        max_attachment_id=num_attachments,
    )
    return res.answer, res.warnings
