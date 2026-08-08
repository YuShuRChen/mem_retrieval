"""Structured fact contracts, normalization, validation, and rendering."""

from __future__ import annotations

import re
from dataclasses import dataclass
from decimal import Decimal
from enum import Enum
from typing import Any, Mapping, Tuple


class StructuredFactKind(str, Enum):
    MONEY = "money"
    PERCENTAGE = "percentage"
    COUNT = "count"
    DATE = "date"
    TIME = "time"
    TIME_RANGE = "time_range"
    DURATION = "duration"
    FREQUENCY = "frequency"
    MEASUREMENT = "measurement"
    DIMENSIONS = "dimensions"


class StructuredFactSource(str, Enum):
    USER = "user"
    ASSISTANT = "assistant"


@dataclass(frozen=True)
class StructuredFact:
    kind: StructuredFactKind
    source: StructuredFactSource
    content: str
    evidence: str
    start: int
    end: int
    normalized: Mapping[str, Any]


NUMBER_WORDS = {
    "zero": 0,
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
    "eleven": 11,
    "twelve": 12,
    "thirteen": 13,
    "fourteen": 14,
    "fifteen": 15,
    "sixteen": 16,
    "seventeen": 17,
    "eighteen": 18,
    "nineteen": 19,
    "twenty": 20,
    "thirty": 30,
    "forty": 40,
    "fifty": 50,
    "sixty": 60,
    "seventy": 70,
    "eighty": 80,
    "ninety": 90,
}

CURRENCY_MAP = {
    "$": "USD",
    "usd": "USD",
    "dollar": "USD",
    "dollars": "USD",
    "€": "EUR",
    "eur": "EUR",
    "euro": "EUR",
    "euros": "EUR",
    "£": "GBP",
    "gbp": "GBP",
    "pound": "GBP",
    "pounds_currency": "GBP",
    "¥": "JPY",
    "jpy": "JPY",
    "yen": "JPY",
}

PERIOD_MAP = {
    "day": "day",
    "daily": "day",
    "per day": "day",
    "a day": "day",
    "week": "week",
    "weekly": "week",
    "per week": "week",
    "a week": "week",
    "month": "month",
    "monthly": "month",
    "per month": "month",
    "a month": "month",
    "year": "year",
    "yearly": "year",
    "annual": "year",
    "annually": "year",
    "per year": "year",
    "a year": "year",
}

DURATION_UNIT_MAP = {
    "sec": "second",
    "secs": "second",
    "second": "second",
    "seconds": "second",
    "min": "minute",
    "mins": "minute",
    "minute": "minute",
    "minutes": "minute",
    "hr": "hour",
    "hrs": "hour",
    "hour": "hour",
    "hours": "hour",
    "day": "day",
    "days": "day",
    "wk": "week",
    "wks": "week",
    "week": "week",
    "weeks": "week",
    "mo": "month",
    "mos": "month",
    "month": "month",
    "months": "month",
    "yr": "year",
    "yrs": "year",
    "year": "year",
    "years": "year",
}

MEASUREMENT_UNIT_MAP = {
    "ft": ("foot", "length"),
    "feet": ("foot", "length"),
    "foot": ("foot", "length"),
    "in": ("inch", "length"),
    "inch": ("inch", "length"),
    "inches": ("inch", "length"),
    "m": ("meter", "length"),
    "meter": ("meter", "length"),
    "meters": ("meter", "length"),
    "cm": ("centimeter", "length"),
    "centimeter": ("centimeter", "length"),
    "centimeters": ("centimeter", "length"),
    "lb": ("pound", "mass"),
    "lbs": ("pound", "mass"),
    "pound": ("pound", "mass"),
    "pounds": ("pound", "mass"),
    "oz": ("ounce", "mass"),
    "ounce": ("ounce", "mass"),
    "ounces": ("ounce", "mass"),
    "kg": ("kilogram", "mass"),
    "kilogram": ("kilogram", "mass"),
    "kilograms": ("kilogram", "mass"),
    "g": ("gram", "mass"),
    "gram": ("gram", "mass"),
    "grams": ("gram", "mass"),
    "gal": ("gallon", "volume"),
    "gallon": ("gallon", "volume"),
    "gallons": ("gallon", "volume"),
    "l": ("liter", "volume"),
    "liter": ("liter", "volume"),
    "liters": ("liter", "volume"),
    "f": ("degree_fahrenheit", "temperature"),
    "fahrenheit": ("degree_fahrenheit", "temperature"),
    "c": ("degree_celsius", "temperature"),
    "celsius": ("degree_celsius", "temperature"),
}


def normalize_number(val: Any) -> Decimal:
    """Normalizes numeric value to Decimal."""
    try:
        if isinstance(val, Decimal):
            d = val
        elif isinstance(val, (int, float)):
            d = Decimal(str(val))
        elif isinstance(val, str):
            cleaned = val.strip().replace(",", "")
            word_val = normalize_number_word(cleaned)
            if word_val is not None:
                d = Decimal(str(word_val))
            elif re.search(r'\d', cleaned):
                cleaned = re.sub(r'^[^\d.-]+', '', cleaned).strip()
                d = Decimal(cleaned)
            else:
                raise ValueError(f"Cannot normalize number: {val!r}")
        else:
            raise ValueError(f"Cannot normalize number: {val!r}")

        if not d.is_finite():
            raise ValueError(f"Number is not finite: {val!r}")
        return d
    except Exception as err:
        if isinstance(err, ValueError):
            raise
        raise ValueError(f"Cannot normalize number: {val!r}") from err



def normalize_number_word(word: str) -> int | None:
    """Converts a number word or hypenated number word into an integer."""
    if not word or not isinstance(word, str):
        return None

    cleaned = word.strip().lower()
    if cleaned in NUMBER_WORDS:
        return NUMBER_WORDS[cleaned]

    parts = re.split(r"[\s-]+", cleaned)
    if len(parts) == 2 and parts[0] in NUMBER_WORDS and parts[1] in NUMBER_WORDS:
        return NUMBER_WORDS[parts[0]] + NUMBER_WORDS[parts[1]]

    return None


def normalize_currency(sym_or_code: str) -> str:
    """Normalizes currency symbol or word to canonical ISO code."""
    cleaned = sym_or_code.strip().lower()
    if cleaned in CURRENCY_MAP:
        return CURRENCY_MAP[cleaned]
    upper = sym_or_code.strip().upper()
    if len(upper) == 3 and upper.isalpha():
        return upper
    raise ValueError(f"Unknown currency: {sym_or_code!r}")


def normalize_period(period_str: str) -> str:
    """Normalizes period expression to singular canonical period."""
    cleaned = period_str.strip().lower()
    if cleaned in PERIOD_MAP:
        return PERIOD_MAP[cleaned]
    raise ValueError(f"Unknown period: {period_str!r}")


def normalize_duration_unit(unit_str: str) -> str:
    """Normalizes duration unit to singular canonical form."""
    cleaned = unit_str.strip().lower()
    if cleaned in DURATION_UNIT_MAP:
        return DURATION_UNIT_MAP[cleaned]
    raise ValueError(f"Unknown duration unit: {unit_str!r}")


def normalize_measurement_unit(unit_str: str) -> Tuple[str, str]:
    """Normalizes measurement unit to (canonical_unit, dimension)."""
    cleaned = unit_str.strip().lower()
    if cleaned in MEASUREMENT_UNIT_MAP:
        return MEASUREMENT_UNIT_MAP[cleaned]
    raise ValueError(f"Unknown measurement unit: {unit_str!r}")


def normalize_object_label(obj_str: str) -> Tuple[str, str]:
    """Normalizes object label to (singular_canonical, surface_object)."""
    surface = obj_str.strip()
    lower = surface.lower()

    if lower.endswith("ies") and len(lower) > 3:
        singular = lower[:-3] + "y"
    elif lower.endswith("es") and len(lower) > 2 and lower[:-2].endswith(("sh", "ch", "x", "z")):
        singular = lower[:-2]
    elif lower.endswith("s") and len(lower) > 1 and not lower.endswith("ss"):
        singular = lower[:-1]
    else:
        singular = lower

    return singular, surface


def normalize_time(hour: int, minute: int, am_pm: str | None = None) -> Tuple[int, int]:
    """Converts 12-hour or 24-hour time representation to normalized (hour, minute)."""
    h = hour
    m = minute

    if not (0 <= m <= 59):
        raise ValueError(f"Minute out of range [0, 59]: {m}")

    if am_pm is not None:
        if not (1 <= h <= 12):
            raise ValueError(f"12-hour clock hour must be in range [1, 12]: {h}")
        ap = am_pm.strip().lower()
        if ap in ("am", "a.m."):
            if h == 12:
                h = 0
        elif ap in ("pm", "p.m."):
            if h < 12:
                h += 12
        else:
            raise ValueError(f"Invalid meridiem indicator: {am_pm!r}")
    else:
        if not (0 <= h <= 23):
            raise ValueError(f"24-hour clock hour must be in range [0, 23]: {h}")

    return h, m


CURRENCY_SYMBOL_MAP = {

    "USD": "$",
    "EUR": "€",
    "GBP": "£",
    "JPY": "¥",
}

UNIT_PLURAL_MAP = {
    "foot": "feet",
    "inch": "inches",
    "pound": "pounds",
    "ounce": "ounces",
    "meter": "meters",
    "centimeter": "centimeters",
    "gram": "grams",
    "kilogram": "kilograms",
    "gallon": "gallons",
    "liter": "liters",
    "degree_fahrenheit": "degrees Fahrenheit",
    "degree_celsius": "degrees Celsius",
    "second": "seconds",
    "minute": "minutes",
    "hour": "hours",
    "day": "days",
    "week": "weeks",
    "month": "months",
    "year": "years",
}


def render_currency(currency_code: str) -> str:
    return CURRENCY_SYMBOL_MAP.get(currency_code.upper(), currency_code.upper())


def render_unit(unit: str, value: Any) -> str:
    try:
        val_num = float(value)
    except (ValueError, TypeError):
        val_num = 2
    if val_num == 1:
        return unit
    return UNIT_PLURAL_MAP.get(unit, f"{unit}s")


def render_structured_fact_content(kind: StructuredFactKind, norm: Mapping[str, Any]) -> str:
    """Renders deterministic content string from normalized fact attributes."""
    if kind == StructuredFactKind.MONEY:
        amount = norm["amount"]
        currency = norm.get("currency", "USD")
        period = norm.get("period")
        sym = render_currency(currency)
        if sym in ("$", "€", "£", "¥"):
            val_str = f"{sym}{amount}"
        else:
            val_str = f"{amount} {sym}"
        if period:
            return f"{val_str} per {period}"
        return val_str

    if kind == StructuredFactKind.PERCENTAGE:
        return f"{norm['value']}%"

    if kind == StructuredFactKind.COUNT:
        return f"{norm['value']} {norm['surface_object'] if 'surface_object' in norm else norm['object']}"

    if kind == StructuredFactKind.DATE:
        y, m, d = norm.get("year"), norm.get("month"), norm.get("day")
        if d:
            return f"{y}-{m:02d}-{d:02d}"
        if m:
            return f"{y}-{m:02d}"
        return f"{y}"

    if kind == StructuredFactKind.TIME:
        h, m = norm["hour"], norm["minute"]
        return f"{h:02d}:{m:02d}"

    if kind == StructuredFactKind.TIME_RANGE:
        sh, sm = norm["start_hour"], norm["start_minute"]
        eh, em = norm["end_hour"], norm["end_minute"]
        return f"{sh:02d}:{sm:02d} to {eh:02d}:{em:02d}"

    if kind == StructuredFactKind.DURATION:
        return f"{norm['value']} {render_unit(norm['unit'], norm['value'])}"

    if kind == StructuredFactKind.FREQUENCY:
        return f"{norm['count']} times per {norm['period']}"

    if kind == StructuredFactKind.MEASUREMENT:
        return f"{norm['value']} {render_unit(norm['unit'], norm['value'])}"

    if kind == StructuredFactKind.DIMENSIONS:
        vals = norm["values"]
        unit = norm["unit"]
        rendered_dims = [f"{v} {render_unit(unit, v)}" for v in vals]
        return " by ".join(rendered_dims)

    raise ValueError(f"Unknown kind for content rendering: {kind}")


def structured_fact_identity(fact: StructuredFact) -> Tuple[Any, ...]:
    """Computes deterministic semantic identity tuple for deduplication."""
    k = fact.kind
    n = fact.normalized

    if k == StructuredFactKind.MONEY:
        return ("money", n["amount"], n["currency"], n.get("period"))

    if k == StructuredFactKind.PERCENTAGE:
        return ("percentage", n["value"])

    if k == StructuredFactKind.COUNT:
        return ("count", n["value"], n["object"])

    if k == StructuredFactKind.DATE:
        return ("date", n.get("year"), n.get("month"), n.get("day"), n.get("precision"))

    if k == StructuredFactKind.TIME:
        return ("time", n["hour"], n["minute"])

    if k == StructuredFactKind.TIME_RANGE:
        return ("time_range", n["start_hour"], n["start_minute"], n["end_hour"], n["end_minute"])

    if k == StructuredFactKind.DURATION:
        return ("duration", n["value"], n["unit"])

    if k == StructuredFactKind.FREQUENCY:
        return ("frequency", n["count"], n["period"])

    if k == StructuredFactKind.MEASUREMENT:
        return ("measurement", n["value"], n["unit"], n["dimension"])

    if k == StructuredFactKind.DIMENSIONS:
        return ("dimensions", tuple(n["values"]), n["unit"], n["dimension"])

    return (k.value, str(n))


def validate_structured_fact(fact: StructuredFact) -> None:
    """Validates that a StructuredFact instance satisfies all structural and domain invariants."""
    if not isinstance(fact.kind, StructuredFactKind):
        raise ValueError(f"Invalid StructuredFactKind: {fact.kind!r}")
    if not isinstance(fact.source, StructuredFactSource):
        raise ValueError(f"Invalid StructuredFactSource: {fact.source!r}")
    if not fact.content or not isinstance(fact.content, str):
        raise ValueError("Content must be non-empty string")
    if not fact.evidence or not isinstance(fact.evidence, str):
        raise ValueError("Evidence must be non-empty string")
    if not (0 <= fact.start < fact.end):
        raise ValueError(f"Invalid character span: start={fact.start}, end={fact.end}")

    n = fact.normalized
    k = fact.kind

    if k == StructuredFactKind.MONEY:
        amt = n.get("amount")
        if not isinstance(amt, Decimal) or not amt.is_finite():
            raise ValueError("Money amount must be finite Decimal")
        if not n.get("currency") or not isinstance(n["currency"], str):
            raise ValueError("Money currency must be non-empty string")
        if n.get("period") is not None and not isinstance(n["period"], str):
            raise ValueError("Money period must be string if set")

    elif k == StructuredFactKind.PERCENTAGE:
        val = n.get("value")
        if not isinstance(val, Decimal) or not val.is_finite():
            raise ValueError("Percentage value must be finite Decimal")

    elif k == StructuredFactKind.COUNT:
        val = n.get("value")
        if not isinstance(val, int) or val < 0:
            raise ValueError("Count value must be int >= 0")
        if not n.get("object") or not isinstance(n["object"], str):
            raise ValueError("Count object must be non-empty string")

    elif k == StructuredFactKind.DATE:
        y, m, d = n.get("year"), n.get("month"), n.get("day")
        if not isinstance(y, int) or y <= 0:
            raise ValueError("Date year must be positive int")
        if m is not None and not (1 <= m <= 12):
            raise ValueError("Date month must be in range [1, 12]")
        if d is not None:
            if m is None:
                raise ValueError("Date day requires month")
            import datetime
            try:
                datetime.date(y, m, d)
            except ValueError as err:
                raise ValueError(f"Invalid calendar date: {y}-{m}-{d}") from err

    elif k == StructuredFactKind.TIME:
        h, m = n.get("hour"), n.get("minute")
        if not isinstance(h, int) or not (0 <= h <= 23):
            raise ValueError("Time hour must be in range [0, 23]")
        if not isinstance(m, int) or not (0 <= m <= 59):
            raise ValueError("Time minute must be in range [0, 59]")

    elif k == StructuredFactKind.TIME_RANGE:
        sh, sm = n.get("start_hour"), n.get("start_minute")
        eh, em = n.get("end_hour"), n.get("end_minute")
        if not isinstance(sh, int) or not (0 <= sh <= 23):
            raise ValueError("Time range start_hour must be in range [0, 23]")
        if not isinstance(sm, int) or not (0 <= sm <= 59):
            raise ValueError("Time range start_minute must be in range [0, 59]")
        if not isinstance(eh, int) or not (0 <= eh <= 23):
            raise ValueError("Time range end_hour must be in range [0, 23]")
        if not isinstance(em, int) or not (0 <= em <= 59):
            raise ValueError("Time range end_minute must be in range [0, 59]")

    elif k == StructuredFactKind.DURATION:
        val = n.get("value")
        if not isinstance(val, Decimal) or val < 0 or not val.is_finite():
            raise ValueError("Duration value must be finite Decimal >= 0")
        if not n.get("unit") or not isinstance(n["unit"], str):
            raise ValueError("Duration unit must be non-empty string")

    elif k == StructuredFactKind.FREQUENCY:
        cnt = n.get("count")
        if not isinstance(cnt, Decimal) or cnt < 0 or not cnt.is_finite():
            raise ValueError("Frequency count must be finite Decimal >= 0")
        if not n.get("period") or not isinstance(n["period"], str):
            raise ValueError("Frequency period must be non-empty string")

    elif k == StructuredFactKind.MEASUREMENT:
        val = n.get("value")
        if not isinstance(val, Decimal) or not val.is_finite():
            raise ValueError("Measurement value must be finite Decimal")
        if not n.get("unit") or not isinstance(n["unit"], str):
            raise ValueError("Measurement unit must be non-empty string")
        if not n.get("dimension") or not isinstance(n["dimension"], str):
            raise ValueError("Measurement dimension must be non-empty string")

    elif k == StructuredFactKind.DIMENSIONS:
        vals = n.get("values")
        if not isinstance(vals, (tuple, list)) or not vals:
            raise ValueError("Dimensions values must be non-empty sequence")
        if any(not isinstance(v, Decimal) or v < 0 or not v.is_finite() for v in vals):
            raise ValueError("Dimensions values must be finite Decimals >= 0")
        if not n.get("unit") or not isinstance(n["unit"], str):
            raise ValueError("Dimensions unit must be non-empty string")

