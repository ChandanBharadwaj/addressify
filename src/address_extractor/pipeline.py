"""Top-level address extraction pipeline (GLiNER backend).

Usage:
    from address_extractor import AddressExtractionPipeline
    from address_extractor.utils.config import load_config

    pipeline = AddressExtractionPipeline()
    results = pipeline.extract(text)
    # results: list[ExtractedAddress]
"""
from __future__ import annotations

import logging

from address_extractor.data.schemas import ExtractedAddress
from address_extractor.gliner.model import GLiNERExtractor
from address_extractor.preprocessing.chunker import SmartChunker, deduplicate_spans
from address_extractor.preprocessing.pipeline import TextPreprocessingPipeline
from address_extractor.utils.config import SystemConfig, load_config

logger = logging.getLogger(__name__)


class AddressExtractionPipeline:
    """End-to-end address extraction: preprocessing → span detection → component parsing."""

    def __init__(self, config: SystemConfig | None = None):
        if config is None:
            config = load_config()
        self.config = config

        self.preprocessor = TextPreprocessingPipeline()
        self._extractor = GLiNERExtractor(config.gliner)
        self._chunker = SmartChunker(
            max_words=config.gliner.max_words_per_chunk,
            overlap_words=config.gliner.overlap_words,
        )

    def extract(self, text: str) -> list[ExtractedAddress]:
        """Extract all addresses from a raw text document."""
        clean_text = self.preprocessor(text)
        if not clean_text.strip():
            return []

        chunks = self._chunker.chunk(clean_text)

        # Pass 1: detect address spans per chunk
        all_raw_spans: list[list[dict]] = []
        for chunk in chunks:
            spans = self._extractor.detect_spans(chunk.text)
            adjusted = [
                {
                    "start": span.start + chunk.char_start,
                    "end": span.end + chunk.char_start,
                    "text": span.text,
                    "confidence": span.confidence,
                }
                for span in spans
            ]
            all_raw_spans.append(adjusted)

        merged_spans = deduplicate_spans(all_raw_spans)
        filtered = [s for s in merged_spans if s["confidence"] >= self.config.gliner.span_threshold]

        if not filtered:
            return []

        # Pass 2: parse components for each detected span
        parsed_list = self._extractor.parse_components_batch([s["text"] for s in filtered])

        results = [
            ExtractedAddress(
                raw=s["text"],
                start=s["start"],
                end=s["end"],
                confidence=s["confidence"],
                components=components,
            )
            for s, components in zip(filtered, parsed_list)
        ]
        results.sort(key=lambda r: r.start)
        return results

    def extract_batch(self, texts: list[str]) -> list[list[ExtractedAddress]]:
        """Extract addresses from a list of documents."""
        return [self.extract(text) for text in texts]
