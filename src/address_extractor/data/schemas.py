"""Pydantic data models for the address extraction system."""
from __future__ import annotations

from typing import Any

from pydantic import BaseModel


class AddressSpan(BaseModel):
    """A raw address span detected in text."""
    text: str
    start: int      # character offset in original text
    end: int        # character offset in original text (exclusive)
    confidence: float


class ParsedComponents(BaseModel):
    """Structured address in standard postal format."""
    address_line_1: str | None = None   # house number + street name
    address_line_2: str | None = None   # unit / apt / suite / floor
    address_line_3: str | None = None   # building, district, neighbourhood
    city: str | None = None
    state: str | None = None            # state / province / region
    postal_code: str | None = None
    country: str | None = None
    country_code: str | None = None     # ISO 3166-1 alpha-2

    def to_dict(self) -> dict[str, str | None]:
        return self.model_dump(exclude_none=False)


class ExtractedAddress(BaseModel):
    """Final output of the pipeline for one detected address."""
    raw: str
    start: int
    end: int
    confidence: float
    components: ParsedComponents

    def to_dict(self) -> dict[str, Any]:
        return {
            "raw": self.raw,
            "start": self.start,
            "end": self.end,
            "confidence": self.confidence,
            "components": self.components.to_dict(),
        }
