"""GLiNER-based address extractor — single model for span detection + component parsing."""
from __future__ import annotations

import logging
from typing import Any

from gliner import GLiNER

from address_extractor.data.schemas import AddressSpan, ParsedComponents
from address_extractor.gliner.labels import (
    COMPONENT_LABELS,
    LABEL_TO_RAW_FIELD,
    SPAN_LABELS,
    assemble_components,
)
from address_extractor.utils.config import GLiNERConfig

logger = logging.getLogger(__name__)


class GLiNERExtractor:
    """Wraps a single GLiNER model for both address span detection and component parsing."""

    def __init__(self, config: GLiNERConfig | None = None):
        self.config = config or GLiNERConfig()
        path = self.config.checkpoint_path or self.config.model_name
        logger.info("Loading GLiNER model: %s", path)
        self._model = GLiNER.from_pretrained(path)

    # ------------------------------------------------------------------
    # Pass 1 — find address spans in text
    # ------------------------------------------------------------------

    # Minimum characters for a span to be considered a real address
    _MIN_SPAN_CHARS = 10

    def detect_spans(
        self,
        text: str,
        threshold: float | None = None,
    ) -> list[AddressSpan]:
        """Detect address spans in *text*. Returns spans sorted by start offset."""
        if not text or not text.strip():
            return []

        th = threshold if threshold is not None else self.config.span_threshold
        raw: list[dict[str, Any]] = self._model.predict_entities(
            text, SPAN_LABELS, threshold=th,
        )

        spans = []
        for ent in raw:
            start = ent.get("start", 0)
            end = ent.get("end", start + len(ent.get("text", "")))
            span_text = ent.get("text", text[start:end])
            if len(span_text) < self._MIN_SPAN_CHARS:
                continue
            spans.append(AddressSpan(
                text=span_text,
                start=start,
                end=end,
                confidence=float(ent.get("score", 0.0)),
            ))

        spans.sort(key=lambda s: s.start)
        return self._merge_adjacent_spans(spans, text)

    @staticmethod
    def _merge_adjacent_spans(
        spans: list[AddressSpan], text: str, gap: int = 5,
    ) -> list[AddressSpan]:
        """Merge spans that overlap or are separated by ≤ *gap* characters."""
        if len(spans) <= 1:
            return spans
        merged: list[AddressSpan] = [spans[0]]
        for s in spans[1:]:
            prev = merged[-1]
            if s.start <= prev.end + gap:
                new_start = min(prev.start, s.start)
                new_end = max(prev.end, s.end)
                merged[-1] = AddressSpan(
                    text=text[new_start:new_end],
                    start=new_start,
                    end=new_end,
                    confidence=max(prev.confidence, s.confidence),
                )
            else:
                merged.append(s)
        return merged

    # ------------------------------------------------------------------
    # Pass 2 — parse a detected address string into components
    # ------------------------------------------------------------------

    def parse_components(
        self,
        address_text: str,
        threshold: float | None = None,
    ) -> ParsedComponents:
        """Parse a single address string into structured components."""
        if not address_text or not address_text.strip():
            return ParsedComponents()

        th = threshold if threshold is not None else self.config.component_threshold
        raw: list[dict[str, Any]] = self._model.predict_entities(
            address_text, COMPONENT_LABELS, threshold=th,
        )

        # Keep highest-score entity per raw field
        best: dict[str, tuple[str, float]] = {}
        for ent in raw:
            label = ent.get("label", "")
            field = LABEL_TO_RAW_FIELD.get(label)
            if field is None:
                continue
            score = float(ent.get("score", 0.0))
            text = ent.get("text", "").strip()
            if not text:
                continue
            if field not in best or score > best[field][1]:
                best[field] = (text, score)

        raw_fields = {k: v[0] for k, v in best.items()}
        assembled = assemble_components(raw_fields)
        return ParsedComponents(**assembled)

    def parse_components_batch(
        self,
        addresses: list[str],
        threshold: float | None = None,
    ) -> list[ParsedComponents]:
        """Parse multiple address strings into components."""
        return [self.parse_components(a, threshold=threshold) for a in addresses]


# ---------------------------------------------------------------------------
# Adapters — thin wrappers so EvaluationFramework can call a stable interface
# ---------------------------------------------------------------------------

class GLiNERSpanAdapter:
    """Wraps GLiNERExtractor to expose a simple ``detect(text)`` interface."""

    def __init__(self, extractor: GLiNERExtractor):
        self._ext = extractor

    def detect(self, text: str) -> list[AddressSpan]:
        return self._ext.detect_spans(text)

    def detect_batch(self, texts: list[str]) -> list[list[AddressSpan]]:
        return [self._ext.detect_spans(t) for t in texts]


class GLiNERParserAdapter:
    """Wraps GLiNERExtractor to expose a simple ``parse_batch()`` interface."""

    def __init__(self, extractor: GLiNERExtractor):
        self._ext = extractor

    def parse(self, address_text: str) -> ParsedComponents:
        return self._ext.parse_components(address_text)

    def parse_batch(self, addresses: list[str]) -> list[ParsedComponents]:
        return self._ext.parse_components_batch(addresses)
