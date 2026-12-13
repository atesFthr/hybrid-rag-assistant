"""Text sanitization helpers against invisible Unicode and hidden prompt-injection payloads."""

from __future__ import annotations

import unicodedata

# Explicit invisible / bidi / zero-width code points commonly abused for stealth smuggling.
_INVISIBLE_CODEPOINTS = frozenset(
    {
        "\u00ad",  # Soft hyphen
        "\u034f",  # Combining grapheme joiner
        "\u061c",  # Arabic letter mark
        "\u180e",  # Mongolian vowel separator
        "\u200b",  # Zero-width space
        "\u200c",  # Zero-width non-joiner
        "\u200d",  # Zero-width joiner
        "\u200e",  # Left-to-right mark
        "\u200f",  # Right-to-left mark
        "\u202a",  # LRE
        "\u202b",  # RLE
        "\u202c",  # PDF
        "\u202d",  # LRO
        "\u202e",  # RLO (bidi override)
        "\u2060",  # Word joiner
        "\u2061",  # Function application
        "\u2062",  # Invisible times
        "\u2063",  # Invisible separator
        "\u2064",  # Invisible plus
        "\u2066",  # LRI
        "\u2067",  # RLI
        "\u2068",  # FSI
        "\u2069",  # PDI
        "\ufeff",  # BOM / ZWNBSP
    }
)


def sanitize_unicode(text: str) -> str:
    """
    Strip invisible Unicode formatting, bidi overrides, Unicode Tags (U+E0000..U+E007F),
    and non-whitespace ASCII/C0/C1 control characters while keeping normal whitespace.
    """
    if not text:
        return text

    out: list[str] = []
    for ch in text:
        if ch in ("\n", "\r", "\t"):
            out.append(ch)
            continue
        code = ord(ch)
        if 0xE0000 <= code <= 0xE007F:
            continue
        if ch in _INVISIBLE_CODEPOINTS:
            continue
        cat = unicodedata.category(ch)
        if cat in ("Cf", "Cc"):
            continue
        out.append(ch)
    return "".join(out)
