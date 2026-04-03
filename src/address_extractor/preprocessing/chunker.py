"""Word-count-based chunker for GLiNER (384-word limit)."""
from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass
class TextChunk:
    text: str
    char_start: int   # start offset in the original document
    char_end: int     # end offset in the original document (exclusive)
    chunk_index: int


class SmartChunker:
    """Paragraph-first, word-count-based chunker.

    Algorithm:
    1. Split on paragraph boundaries (\\n\\n) — addresses never span paragraphs.
    2. Short paragraphs (≤ max_words) become a single chunk.
    3. Long paragraphs are split on sentence boundaries, grouped with overlap.
    4. Sentences exceeding max_words are hard-split on whitespace.
    """

    _SENT_SPLIT = re.compile(r"(?<=[.!?])\s+|(?<=\n)\n+")

    def __init__(self, max_words: int = 300, overlap_words: int = 50):
        self.max_words = max_words
        self.overlap_words = overlap_words

    def chunk(self, text: str) -> list[TextChunk]:
        if not text or not text.strip():
            return []

        if self._word_count(text) <= self.max_words:
            return [TextChunk(text=text, char_start=0, char_end=len(text), chunk_index=0)]

        paragraphs = self._split_paragraphs(text)
        chunks: list[TextChunk] = []

        for para_text, para_start, para_end in paragraphs:
            if self._word_count(para_text) <= self.max_words:
                chunks.append(TextChunk(
                    text=para_text, char_start=para_start,
                    char_end=para_end, chunk_index=len(chunks),
                ))
            else:
                sentences = self._split_sentences(para_text, para_start)
                for ch in self._group_sentences(sentences):
                    chunks.append(TextChunk(
                        text=ch[0], char_start=ch[1],
                        char_end=ch[2], chunk_index=len(chunks),
                    ))

        return chunks

    @staticmethod
    def _word_count(text: str) -> int:
        return len(text.split())

    @staticmethod
    def _split_paragraphs(text: str) -> list[tuple[str, int, int]]:
        parts: list[tuple[str, int, int]] = []
        for match in re.finditer(r"(?:(?!\n\n).)+(?:\n(?!\n)(?:(?!\n\n).)*)*", text, re.DOTALL):
            para = match.group()
            if para.strip():
                parts.append((para, match.start(), match.end()))
        return parts if parts else [(text, 0, len(text))]

    def _split_sentences(self, text: str, base_offset: int) -> list[tuple[str, int, int]]:
        result: list[tuple[str, int, int]] = []
        pos = 0
        for m in self._SENT_SPLIT.finditer(text):
            end = m.end()
            sent = text[pos:end]
            if sent.strip():
                result.append((sent, base_offset + pos, base_offset + end))
            pos = end
        if pos < len(text) and text[pos:].strip():
            result.append((text[pos:], base_offset + pos, base_offset + len(text)))
        return result if result else [(text, base_offset, base_offset + len(text))]

    def _group_sentences(self, sentences: list[tuple[str, int, int]]) -> list[tuple[str, int, int]]:
        chunks: list[tuple[str, int, int]] = []
        buf: list[tuple[str, int, int]] = []
        buf_wc = 0

        for sent_text, s_start, s_end in sentences:
            s_wc = self._word_count(sent_text)
            if s_wc > self.max_words:
                if buf:
                    chunks.append(self._merge_buf(buf))
                    buf, buf_wc = [], 0
                chunks.extend(self._hard_split(sent_text, s_start))
                continue
            if buf_wc + s_wc > self.max_words and buf:
                chunks.append(self._merge_buf(buf))
                buf = self._trailing_overlap(buf)
                buf_wc = sum(self._word_count(s) for s, _, _ in buf)
            buf.append((sent_text, s_start, s_end))
            buf_wc += s_wc

        if buf:
            chunks.append(self._merge_buf(buf))
        return chunks

    @staticmethod
    def _merge_buf(buf: list[tuple[str, int, int]]) -> tuple[str, int, int]:
        return ("".join(s for s, _, _ in buf), buf[0][1], buf[-1][2])

    def _trailing_overlap(self, buf: list[tuple[str, int, int]]) -> list[tuple[str, int, int]]:
        kept: list[tuple[str, int, int]] = []
        total = 0
        for sent in reversed(buf):
            wc = self._word_count(sent[0])
            if total + wc > self.overlap_words:
                break
            kept.insert(0, sent)
            total += wc
        return kept

    def _hard_split(self, text: str, char_offset: int) -> list[tuple[str, int, int]]:
        words = text.split()
        chunks: list[tuple[str, int, int]] = []
        step = max(1, self.max_words - self.overlap_words)
        i = 0
        while i < len(words):
            batch = words[i: i + self.max_words]
            fragment = " ".join(batch)
            frag_start = text.find(batch[0], sum(len(w) + 1 for w in words[:i]))
            if frag_start < 0:
                frag_start = 0
            chunks.append((fragment, char_offset + frag_start, char_offset + frag_start + len(fragment)))
            i += step
        return chunks


def deduplicate_spans(spans_per_chunk: list[list[dict]], overlap_iou_threshold: float = 0.5) -> list[dict]:
    """Merge predicted address spans from overlapping chunks, deduplicating by IoU."""
    all_spans = [span for chunk_spans in spans_per_chunk for span in chunk_spans]
    all_spans.sort(key=lambda s: s["start"])

    merged: list[dict] = []
    for span in all_spans:
        if not merged:
            merged.append(span)
            continue
        prev = merged[-1]
        iou = _iou(prev["start"], prev["end"], span["start"], span["end"])
        if iou >= overlap_iou_threshold:
            if span["confidence"] > prev["confidence"]:
                merged[-1] = {
                    "start": min(prev["start"], span["start"]),
                    "end": max(prev["end"], span["end"]),
                    "text": span["text"],
                    "confidence": span["confidence"],
                }
        else:
            merged.append(span)
    return merged


def _iou(s1: int, e1: int, s2: int, e2: int) -> float:
    intersection = max(0, min(e1, e2) - max(s1, s2))
    union = max(e1, e2) - min(s1, s2)
    return intersection / union if union > 0 else 0.0
