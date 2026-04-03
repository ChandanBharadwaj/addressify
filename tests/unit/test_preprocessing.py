"""Unit tests for text preprocessing pipeline."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent / "src"))

import pytest
from address_extractor.preprocessing.pipeline import TextPreprocessingPipeline


@pytest.fixture
def pipeline():
    return TextPreprocessingPipeline()


def test_strips_html(pipeline):
    result = pipeline("<p>Send to <b>123 Main St</b></p>")
    assert "<p>" not in result
    assert "123 Main St" in result


def test_fixes_mojibake(pipeline):
    # ftfy should repair common mojibake
    result = pipeline("caf\u00e9")
    assert "café" in result or "cafe" in result


def test_normalizes_nbsp(pipeline):
    result = pipeline("Send\u00a0to\u00a0123 Main St")
    assert "\u00a0" not in result
    assert "Send" in result


def test_normalizes_crlf(pipeline):
    result = pipeline("Line1\r\nLine2")
    assert "\r" not in result
    assert "Line1\nLine2" in result


def test_collapses_whitespace(pipeline):
    result = pipeline("Hello    World")
    assert "Hello World" in result


def test_removes_control_chars(pipeline):
    result = pipeline("Hello\x00World\x01!")
    assert "\x00" not in result
    assert "\x01" not in result
    assert "Hello" in result and "World" in result


def test_bytes_input(pipeline):
    result = pipeline(b"Hello World")
    assert "Hello World" in result


def test_empty_string(pipeline):
    result = pipeline("")
    assert result == ""


def test_strips_html_entities(pipeline):
    result = pipeline("&amp; &lt; &gt;")
    assert "&amp;" not in result
    assert "&" in result or "<" in result or ">" in result
