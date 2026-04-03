"""Unit tests for Pydantic data schemas."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent / "src"))

from address_extractor.data.schemas import AddressSpan, ExtractedAddress, ParsedComponents


def test_address_span():
    span = AddressSpan(text="123 Main St", start=10, end=21, confidence=0.92)
    assert span.text == "123 Main St"
    assert span.confidence == 0.92


def test_parsed_components_to_dict():
    comp = ParsedComponents(address_line_1="123 Main St", city="Boston", postal_code="02101")
    d = comp.to_dict()
    assert d["address_line_1"] == "123 Main St"
    assert d["city"] == "Boston"
    assert d["state"] is None


def test_extracted_address_to_dict():
    addr = ExtractedAddress(
        raw="123 Main St Boston MA",
        start=5,
        end=25,
        confidence=0.91,
        components=ParsedComponents(address_line_1="123 Main St", city="Boston", state="MA"),
    )
    d = addr.to_dict()
    assert d["raw"] == "123 Main St Boston MA"
    assert d["components"]["address_line_1"] == "123 Main St"
    assert d["components"]["city"] == "Boston"
