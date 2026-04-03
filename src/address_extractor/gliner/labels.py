"""GLiNER label definitions for address extraction."""
import re

# Pass 1: detect address spans in raw text
# Multiple labels improve recall for edge cases (Suite/Flat/PO Box prefixed addresses)
SPAN_LABELS: list[str] = ["address", "mailing address"]

# Pass 2: parse an address string into components
COMPONENT_LABELS: list[str] = [
    "house number",
    "street name",
    "apartment",
    "building name",
    "district",
    "city",
    "state",
    "postal code",
    "country",
]

# Map GLiNER label → intermediate field used during assembly
LABEL_TO_RAW_FIELD: dict[str, str] = {
    "house number": "house_number",
    "street name": "street_name",
    "apartment": "unit",
    "building name": "building",
    "district": "district",
    "city": "city",
    "state": "state",
    "postal code": "postal_code",
    "country": "country",
}

# Regex: leading digits (possibly with letter suffix like "123B") at start of street name
_LEADING_NUMBER = re.compile(r"^(\d+[A-Za-z]?)\s+(.+)$")

# Country name → ISO 3166-1 alpha-2 (common mappings)
_COUNTRY_CODE_MAP: dict[str, str] = {
    "united states": "US", "usa": "US", "us": "US", "united states of america": "US",
    "united kingdom": "UK", "uk": "UK", "great britain": "GB", "england": "GB",
    "canada": "CA", "france": "FR", "germany": "DE", "deutschland": "DE",
    "spain": "ES", "espana": "ES", "españa": "ES",
    "italy": "IT", "italia": "IT",
    "netherlands": "NL", "holland": "NL",
    "brazil": "BR", "brasil": "BR",
    "australia": "AU", "japan": "JP", "china": "CN", "india": "IN",
    "mexico": "MX", "méxico": "MX",
    "south korea": "KR", "korea": "KR",
    "argentina": "AR", "south africa": "ZA",
    "poland": "PL", "portugal": "PT",
    "sweden": "SE", "norway": "NO", "denmark": "DK", "finland": "FI",
    "switzerland": "CH", "austria": "AT", "belgium": "BE",
    "new zealand": "NZ", "singapore": "SG",
    "ireland": "IE", "scotland": "GB", "wales": "GB",
    "russia": "RU", "turkey": "TR", "egypt": "EG", "nigeria": "NG",
    "philippines": "PH", "indonesia": "ID", "malaysia": "MY", "thailand": "TH",
    "vietnam": "VN", "colombia": "CO", "chile": "CL", "peru": "PE",
    "czech republic": "CZ", "czechia": "CZ",
    "romania": "RO", "hungary": "HU", "greece": "GR",
    "israel": "IL", "saudi arabia": "SA",
    "united arab emirates": "AE", "uae": "AE",
}


def country_to_code(name: str | None) -> str | None:
    """Derive ISO 3166-1 alpha-2 from a country name. Returns None if unknown."""
    if not name:
        return None
    key = name.strip().lower()
    # Direct match
    if key in _COUNTRY_CODE_MAP:
        return _COUNTRY_CODE_MAP[key]
    # Already a 2-letter code
    if len(key) == 2 and key.isalpha():
        return key.upper()
    return None


def assemble_components(raw: dict[str, str]) -> dict[str, str | None]:
    """Turn raw GLiNER fields into the standard address output format.

    Input fields: house_number, street_name, unit, building, district,
                  city, state, postal_code, country
    Output fields: address_line_1, address_line_2, address_line_3,
                   city, state, postal_code, country, country_code
    """
    house_num = raw.get("house_number", "")
    street = raw.get("street_name", "")

    # If street_name contains leading number and house_number is empty, split it
    if not house_num and street:
        m = _LEADING_NUMBER.match(street)
        if m:
            house_num = m.group(1)
            street = m.group(2)

    # Address Line 1: house number + street name
    parts_1 = [p for p in (house_num, street) if p]
    address_line_1 = " ".join(parts_1) or None

    # Address Line 2: unit / apartment
    address_line_2 = raw.get("unit") or None

    # Address Line 3: building name or district
    parts_3 = [p for p in (raw.get("building"), raw.get("district")) if p]
    address_line_3 = ", ".join(parts_3) or None

    country_name = raw.get("country")

    return {
        "address_line_1": address_line_1,
        "address_line_2": address_line_2,
        "address_line_3": address_line_3,
        "city": raw.get("city") or None,
        "state": raw.get("state") or None,
        "postal_code": raw.get("postal_code") or None,
        "country": country_name or None,
        "country_code": country_to_code(country_name),
    }
