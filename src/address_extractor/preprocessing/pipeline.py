"""Text preprocessing pipeline.

Applies a fixed sequence of normalization steps to raw text before
feeding it into the GLiNER span detector.

Steps (in order):
1. Encoding detection & mojibake repair (chardet + ftfy)
2. Unicode NFC normalization
3. HTML/markup stripping
4. Whitespace normalization (NBSP, zero-width, multiple spaces)
5. Line-ending normalization (CRLF → LF)
6. Control character removal (preserves \\n and \\t)
7. Language detection tag (stored in metadata, not removed from text)
"""
from __future__ import annotations

import html
import re
import unicodedata

import chardet
import ftfy


class TextPreprocessingPipeline:
    """Stateless text preprocessing pipeline. Thread-safe."""

    # HTML tag pattern
    _HTML_TAG = re.compile(r"<[^>]+>", re.DOTALL)

    # Zero-width and other invisible non-printing characters to normalise
    _INVISIBLE = re.compile(r"[\u00a0\u00ad\u200b-\u200f\u202a-\u202e\u2060\ufeff]")

    # Multiple whitespace (excluding newlines)
    _MULTI_SPACE = re.compile(r"[ \t]+")

    # Multiple blank lines → single blank line
    _MULTI_BLANK = re.compile(r"\n{3,}")

    # Control characters (keep \n \t \r)
    _CTRL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")

    def __call__(self, text: str | bytes) -> str:
        """Run the full preprocessing pipeline and return clean UTF-8 text."""
        text = self._fix_encoding(text)
        text = self._normalize_unicode(text)
        text = self._strip_html(text)
        text = self._normalize_whitespace(text)
        text = self._normalize_line_endings(text)
        text = self._remove_control_chars(text)
        return text.strip()

    # ------------------------------------------------------------------
    # Individual steps
    # ------------------------------------------------------------------

    def _fix_encoding(self, text: str | bytes) -> str:
        """Detect encoding if bytes, then repair mojibake with ftfy."""
        if isinstance(text, bytes):
            detected = chardet.detect(text)
            encoding = detected.get("encoding") or "utf-8"
            text = text.decode(encoding, errors="replace")
        return ftfy.fix_text(text)

    def _normalize_unicode(self, text: str) -> str:
        """NFC normalization + collapse invisible/special whitespace to space."""
        text = unicodedata.normalize("NFC", text)
        # Replace non-breaking space and other invisible chars with regular space
        text = self._INVISIBLE.sub(" ", text)
        return text

    def _strip_html(self, text: str) -> str:
        """Remove HTML tags and unescape HTML entities."""
        if "<" in text and ">" in text:
            text = self._HTML_TAG.sub(" ", text)
            text = html.unescape(text)
        return text

    def _normalize_whitespace(self, text: str) -> str:
        """Collapse runs of spaces/tabs to a single space (per line)."""
        lines = text.split("\n")
        lines = [self._MULTI_SPACE.sub(" ", line).strip() for line in lines]
        text = "\n".join(lines)
        # Collapse 3+ consecutive blank lines to 2
        text = self._MULTI_BLANK.sub("\n\n", text)
        return text

    def _normalize_line_endings(self, text: str) -> str:
        return text.replace("\r\n", "\n").replace("\r", "\n")

    def _remove_control_chars(self, text: str) -> str:
        return self._CTRL.sub("", text)

    def detect_language(self, text: str) -> str:
        """Return ISO 639-1 language code, or 'unknown' on failure."""
        try:
            from langdetect import detect
            return detect(text)
        except Exception:
            return "unknown"
