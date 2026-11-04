"""Deterministic structured fact recognition and extraction."""

from __future__ import annotations

import re
from decimal import Decimal
from types import MappingProxyType
from typing import Any, List, Set, Tuple

from src.methods.tag_graph.ingestion.structured_facts import (
    DURATION_UNIT_MAP,
    MEASUREMENT_UNIT_MAP,
    NUMBER_WORDS,
    PERIOD_MAP,
    StructuredFact,
    StructuredFactKind,
    StructuredFactSource,
    normalize_currency,
    normalize_duration_unit,
    normalize_measurement_unit,
    normalize_number,
    normalize_number_word,
    normalize_object_label,
    normalize_period,
    normalize_time,
    render_structured_fact_content,
    structured_fact_identity,
    validate_structured_fact,
)

EXPECTED_DATA_ERRORS = (
    ValueError,
    ArithmeticError,
    OverflowError,
)

STRUCTURED_EXTRACTION_POLICY_VERSION = "structured_extraction_v2"


KIND_PRECEDENCE = [
    StructuredFactKind.TIME_RANGE,
    StructuredFactKind.DIMENSIONS,
    StructuredFactKind.MONEY,
    StructuredFactKind.FREQUENCY,
    StructuredFactKind.DATE,
    StructuredFactKind.TIME,
    StructuredFactKind.DURATION,
    StructuredFactKind.PERCENTAGE,
    StructuredFactKind.MEASUREMENT,
    StructuredFactKind.COUNT,
]

PRECEDENCE_MAP = {kind: idx for idx, kind in enumerate(KIND_PRECEDENCE)}

EXCLUDED_COUNT_NOUNS: Set[str] = (
    set(DURATION_UNIT_MAP.keys())
    | set(MEASUREMENT_UNIT_MAP.keys())
    | set(PERIOD_MAP.keys())
    | {
        "dollar",
        "dollars",
        "euro",
        "euros",
        "yen",
        "cent",
        "cents",
        "percent",
        "percentage",
        "time",
        "times",
        "am",
        "pm",
        "a.m.",
        "p.m.",
        "per",
        "a",
        "an",
        "by",
        "to",
        "for",
        "in",
        "at",
        "on",
        "from",
        "until",
        "and",
        "or",
        "of",
        "january",
        "february",
        "march",
        "april",
        "may",
        "june",
        "july",
        "august",
        "september",
        "october",
        "november",
        "december",
        "jan",
        "feb",
        "mar",
        "apr",
        "jun",
        "jul",
        "aug",
        "sep",
        "oct",
        "nov",
        "dec",
    }
)

NUM_WORD_PATTERN = r"(?i:\b(?:zero|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|twenty)(?:[\s-](?:one|two|three|four|five|six|seven|eight|nine))?\b)"
NUM_PATTERN = r"(?:\d{1,3}(?:,\d{3})+|\d+(?:\.\d+)?)"
ANY_NUM_PATTERN = rf"(?:{NUM_PATTERN}|{NUM_WORD_PATTERN})"

MONEY_RE = re.compile(
    rf"(?i:(?<!\w)(?P<sign_sym>[-+])?\s*(?P<currency_sym>\$|€|£|¥)\s*(?P<amount_sym>{NUM_PATTERN})(?:\s*(?:per|\/|a)\s*(?P<period_sym>day|daily|week|weekly|month|monthly|year|yearly|annual))?\b|"
    rf"(?<!\w)(?P<sign_word>[-+])?\s*(?P<amount_word>{ANY_NUM_PATTERN})\s*(?P<currency_word>dollars?|euros?|yen|usd|eur|gbp|jpy)\s*(?:(?:per|\/|a)\s*(?P<period_word>day|daily|week|weekly|month|monthly|year|yearly|annual))?\b)"
)

PERCENT_RE = re.compile(
    rf"(?<![\w+\-])(?P<sign>[-+])?\s*(?P<value>{NUM_PATTERN})\s*(?P<symbol>%|(?:percent|per cent)\b)",
    re.IGNORECASE,
)


COUNT_RE = re.compile(
    rf"(?<![\w+\-])(?P<value>{ANY_NUM_PATTERN})\s+(?P<object>[a-zA-Z]{{2,}}(?:\s+[a-zA-Z]{{2,}})?)\b",
    re.IGNORECASE,
)

PREPOSITION_BOUNDARY_WORDS: Set[str] = {
    "in",
    "on",
    "at",
    "for",
    "from",
    "to",
    "with",
    "without",
    "by",
    "of",
    "a",
    "an",
    "the",
    "under",
}

DATE_RE = re.compile(
    r"(?i:(?<![\w+\-])(?P<month_str>january|february|march|april|may|june|july|august|september|october|november|december|jan|feb|mar|apr|jun|jul|aug|sep|oct|nov|dec)\s+(?P<day>\d{1,2})(?:st|nd|rd|th)?(?:,\s*|\s+)(?P<year>\d{4})\b|"
    r"(?<![\w+\-])(?P<iso_year>\d{4})-(?P<iso_month>\d{2})-(?P<iso_day>\d{2})\b|"
    r"(?<![\w+\-])(?P<month_str2>january|february|march|april|may|june|july|august|september|october|november|december|jan|feb|mar|apr|jun|jul|aug|sep|oct|nov|dec)\s+(?P<year2>\d{4})\b)",
)

TIME_RE = re.compile(
    r"(?i:(?<![\w+\-])(?P<hour>\d{1,2}):(?P<minute>\d{2})\s*(?P<ampm>am|pm|a\.m\.|p\.m\.)?\b|(?<![\w+\-])(?P<hour_only>\d{1,2})\s*(?P<ampm_only>am|pm|a\.m\.|p\.m\.)\b)",
)

TIME_RANGE_RE = re.compile(
    r"(?i:(?<![\w+\-])(?:from\s+)?(?P<h1 >\d{1,2})(?::(?P<m1>\d{2}))?\s*(?P<ap1>am|pm|a\.m\.|p\.m\.)?\s*(?:to|-|–|until)\s*(?P<h2 >\d{1,2})(?::(?P<m2>\d{2}))?\s*(?P<ap2>am|pm|a\.m\.|p\.m\.)?\b)".replace("h1 ", "h1").replace("h2 ", "h2"),
)

DURATION_RE = re.compile(
    rf"(?<![\w+\-])(?P<value>{ANY_NUM_PATTERN})\s*(?P<unit>seconds?|secs?|minutes?|mins?|hours?|hrs?|days?|weeks?|wks?|months?|mos?|years?|yrs?)\b",
    re.IGNORECASE,
)

FREQUENCY_RE = re.compile(
    rf"(?<![\w+\-])(?:(?P<word>once|twice)|(?P<count>{ANY_NUM_PATTERN})\s*times?)\s*(?:per|\/|a)\s*(?P<period>day|daily|week|weekly|month|monthly|year|yearly|annual)\b",
    re.IGNORECASE,
)

MEASUREMENT_RE = re.compile(
    rf"(?<![\w+\-])(?P<sign>[-+])?\s*(?P<value>{NUM_PATTERN})\s*(?P<unit>feet|foot|ft|inches|inch|in|meters?|m|centimeters?|cm|pounds?|lbs?|lb|ounces?|oz|kilograms?|kg|grams?|g|gallons?|gal|liters?|l|celsius|fahrenheit)\b",
    re.IGNORECASE,
)

DIMENSIONS_RE = re.compile(
    rf"(?<![\w+\-])(?P<v1>{NUM_PATTERN})\s*(?P<u1>feet|foot|ft|inches|inch|in|meters?|m|centimeters?|cm|'|\")?\s*(?:by|x|×)\s*(?P<v2>{NUM_PATTERN})\s*(?P<u2>feet|foot|ft|inches|inch|in|meters?|m|centimeters?|cm|'|\")\b",
    re.IGNORECASE,
)

MONTH_MAP = {
    "january": 1, "jan": 1,
    "february": 2, "feb": 2,
    "march": 3, "mar": 3,
    "april": 4, "apr": 4,
    "may": 5,
    "june": 6, "jun": 6,
    "july": 7, "jul": 7,
    "august": 8, "aug": 8,
    "september": 9, "sep": 9,
    "october": 10, "oct": 10,
    "november": 11, "nov": 11,
    "december": 12, "dec": 12,
}


def _try_build_fact(
    kind: StructuredFactKind,
    source: StructuredFactSource,
    text: str,
    start: int,
    end: int,
    normalized: Mapping[str, Any],
) -> StructuredFact | None:
    """Safely construct and validate a StructuredFact, returning None on expected error."""
    if not (0 <= start < end <= len(text)):
        return None
    evidence = text[start:end]
    try:
        content = render_structured_fact_content(kind, normalized)
        fact = StructuredFact(
            kind=kind,
            source=source,
            content=content,
            evidence=evidence,
            start=start,
            end=end,
            normalized=MappingProxyType(dict(normalized)),
        )
        validate_structured_fact(fact)
        return fact
    except EXPECTED_DATA_ERRORS:
        return None


def _extract_money(text: str, source: StructuredFactSource) -> List[StructuredFact]:
    facts = []
    for m in MONEY_RE.finditer(text):
        try:
            sign = m.group("sign_sym") or m.group("sign_word")
            sign_group = "sign_sym" if m.group("sign_sym") else "sign_word"
            range_separator = False
            if sign == "-" and facts:
                sign_start = m.start(sign_group)
                previous = facts[-1]
                separator_gap = text[previous.end:sign_start]
                range_separator = (
                    previous.end <= sign_start
                    and "\n" not in separator_gap
                    and "\r" not in separator_gap
                    and not separator_gap.strip()
                )
            if m.group("currency_sym"):
                amount = normalize_number(m.group("amount_sym"))
                currency = normalize_currency(m.group("currency_sym"))
                period_raw = m.group("period_sym")
                fact_start = (
                    m.start(sign_group)
                    if sign and not range_separator
                    else m.start("currency_sym")
                )
            else:
                amount = normalize_number(m.group("amount_word"))
                currency = normalize_currency(m.group("currency_word"))
                period_raw = m.group("period_word")
                fact_start = (
                    m.start(sign_group)
                    if sign and not range_separator
                    else m.start("amount_word")
                )

            if sign == "-" and not range_separator:
                amount = -amount

            period = normalize_period(period_raw) if period_raw else None
            norm = {"amount": amount, "currency": currency, "period": period}
            fact = _try_build_fact(
                StructuredFactKind.MONEY,
                source,
                text,
                fact_start,
                m.end(),
                norm,
            )
            if fact is not None:
                facts.append(fact)
        except EXPECTED_DATA_ERRORS:
            continue
    return facts


def _extract_percentages(text: str, source: StructuredFactSource) -> List[StructuredFact]:
    facts = []
    for m in PERCENT_RE.finditer(text):
        try:
            val = normalize_number(m.group("value"))
            if m.group("sign") == "-":
                val = -val
            norm = {"value": val}
            fact = _try_build_fact(StructuredFactKind.PERCENTAGE, source, text, m.start(), m.end(), norm)
            if fact is not None:
                facts.append(fact)
        except EXPECTED_DATA_ERRORS:
            continue
    return facts


def _extract_counts(text: str, source: StructuredFactSource) -> List[StructuredFact]:
    facts = []
    for m in COUNT_RE.finditer(text):
        try:
            obj_raw = m.group("object").strip()
            words = obj_raw.split()
            if not words:
                continue

            first_word = words[0].lower()
            if first_word in EXCLUDED_COUNT_NOUNS or first_word in PREPOSITION_BOUNDARY_WORDS:
                continue

            if len(words) > 1 and words[1].lower() in PREPOSITION_BOUNDARY_WORDS:
                obj_raw = words[0]

            prev_text = text[:m.start()].strip().lower()
            if prev_text and (prev_text.endswith("model") or prev_text.endswith("iphone") or prev_text.endswith("gpt")):
                continue

            val_num = normalize_number(m.group("value"))
            if val_num < 0 or val_num != val_num.to_integral_value():
                continue
            val = int(val_num)

            singular, surface = normalize_object_label(obj_raw)

            value_raw = m.group("value")
            val_start = text.find(value_raw, m.start(), m.end())
            obj_start = text.find(obj_raw, m.start() + len(value_raw), m.end())
            end_pos = obj_start + len(obj_raw) if obj_start != -1 else m.end()

            norm = {"value": val, "object": singular, "surface_object": surface}
            fact = _try_build_fact(StructuredFactKind.COUNT, source, text, m.start(), end_pos, norm)
            if fact is not None:
                facts.append(fact)
        except EXPECTED_DATA_ERRORS:
            continue
    return facts


def _extract_dates(text: str, source: StructuredFactSource) -> List[StructuredFact]:
    facts = []
    for m in DATE_RE.finditer(text):
        try:
            if m.group("iso_year"):
                year = int(m.group("iso_year"))
                month = int(m.group("iso_month"))
                day = int(m.group("iso_day"))
                norm = {"year": year, "month": month, "day": day, "precision": "day"}
            elif m.group("month_str"):
                month = MONTH_MAP[m.group("month_str").lower()]
                day = int(m.group("day"))
                year = int(m.group("year"))
                norm = {"year": year, "month": month, "day": day, "precision": "day"}
            elif m.group("month_str2"):
                month = MONTH_MAP[m.group("month_str2").lower()]
                year = int(m.group("year2"))
                norm = {"year": year, "month": month, "day": None, "precision": "month"}
            else:
                continue

            fact = _try_build_fact(StructuredFactKind.DATE, source, text, m.start(), m.end(), norm)
            if fact is not None:
                facts.append(fact)
        except EXPECTED_DATA_ERRORS:
            continue
    return facts


def _extract_times(text: str, source: StructuredFactSource) -> List[StructuredFact]:
    facts = []
    for m in TIME_RE.finditer(text):
        try:
            if m.group("hour_only"):
                hour = int(m.group("hour_only"))
                minute = 0
                ampm = m.group("ampm_only")
            else:
                hour = int(m.group("hour"))
                minute = int(m.group("minute"))
                ampm = m.group("ampm")

            h, min_val = normalize_time(hour, minute, ampm)
            norm = {"hour": h, "minute": min_val}
            fact = _try_build_fact(StructuredFactKind.TIME, source, text, m.start(), m.end(), norm)
            if fact is not None:
                facts.append(fact)
        except EXPECTED_DATA_ERRORS:
            continue
    return facts


def _extract_time_ranges(text: str, source: StructuredFactSource) -> List[StructuredFact]:
    facts = []
    for m in TIME_RANGE_RE.finditer(text):
        try:
            h1 = int(m.group("h1"))
            has_m1 = m.group("m1") is not None
            m1 = int(m.group("m1")) if has_m1 else 0
            ap1 = m.group("ap1")

            h2 = int(m.group("h2"))
            has_m2 = m.group("m2") is not None
            m2 = int(m.group("m2")) if has_m2 else 0
            ap2 = m.group("ap2")

            if not ap1 and not has_m1:
                continue
            if not ap2 and not has_m2:
                continue

            sh, sm = normalize_time(h1, m1, ap1)
            eh, em = normalize_time(h2, m2, ap2)
            norm = {"start_hour": sh, "start_minute": sm, "end_hour": eh, "end_minute": em}
            start_pos = m.start("h1")
            fact = _try_build_fact(StructuredFactKind.TIME_RANGE, source, text, start_pos, m.end(), norm)
            if fact is not None:
                facts.append(fact)
        except EXPECTED_DATA_ERRORS:
            continue
    return facts


def _extract_durations(text: str, source: StructuredFactSource) -> List[StructuredFact]:
    facts = []
    for m in DURATION_RE.finditer(text):
        try:
            val = normalize_number(m.group("value"))
            if val < 0:
                continue
            unit = normalize_duration_unit(m.group("unit"))
            norm = {"value": val, "unit": unit}
            fact = _try_build_fact(StructuredFactKind.DURATION, source, text, m.start(), m.end(), norm)
            if fact is not None:
                facts.append(fact)
        except EXPECTED_DATA_ERRORS:
            continue
    return facts


def _extract_frequencies(text: str, source: StructuredFactSource) -> List[StructuredFact]:
    facts = []
    for m in FREQUENCY_RE.finditer(text):
        try:
            if m.group("word"):
                w = m.group("word").lower()
                count = Decimal("1") if w == "once" else Decimal("2")
            else:
                count = normalize_number(m.group("count"))
                if count < 0:
                    continue

            period = normalize_period(m.group("period"))
            norm = {"count": count, "period": period}
            fact = _try_build_fact(StructuredFactKind.FREQUENCY, source, text, m.start(), m.end(), norm)
            if fact is not None:
                facts.append(fact)
        except EXPECTED_DATA_ERRORS:
            continue
    return facts


def _extract_measurements(text: str, source: StructuredFactSource) -> List[StructuredFact]:
    facts = []
    for m in MEASUREMENT_RE.finditer(text):
        try:
            val = normalize_number(m.group("value"))
            if m.group("sign") == "-":
                val = -val
            unit, dim = normalize_measurement_unit(m.group("unit"))
            norm = {"value": val, "unit": unit, "dimension": dim}
            fact = _try_build_fact(StructuredFactKind.MEASUREMENT, source, text, m.start(), m.end(), norm)
            if fact is not None:
                facts.append(fact)
        except EXPECTED_DATA_ERRORS:
            continue
    return facts


def _extract_dimensions(text: str, source: StructuredFactSource) -> List[StructuredFact]:
    facts = []
    for m in DIMENSIONS_RE.finditer(text):
        try:
            v1 = normalize_number(m.group("v1"))
            v2 = normalize_number(m.group("v2"))
            if v1 < 0 or v2 < 0:
                continue
            u2 = m.group("u2")
            u1 = m.group("u1") or u2
            if u1.startswith("'") or u1.startswith('"'):
                u1 = "feet" if u1.startswith("'") else "inches"
            if u2.startswith("'") or u2.startswith('"'):
                u2 = "feet" if u2.startswith("'") else "inches"

            unit1, dim1 = normalize_measurement_unit(u1)
            unit2, dim2 = normalize_measurement_unit(u2)

            if unit1 != unit2 or dim1 != dim2:
                continue

            norm = {"values": (v1, v2), "unit": unit1, "dimension": dim1}
            fact = _try_build_fact(StructuredFactKind.DIMENSIONS, source, text, m.start(), m.end(), norm)
            if fact is not None:
                facts.append(fact)
        except EXPECTED_DATA_ERRORS:
            continue
    return facts


def _resolve_overlaps(facts: List[StructuredFact]) -> List[StructuredFact]:
    if not facts:
        return []

    def sort_key(f: StructuredFact):
        p_rank = PRECEDENCE_MAP[f.kind]
        span_len = f.end - f.start
        return (p_rank, -span_len, f.start)

    sorted_candidates = sorted(facts, key=sort_key)
    accepted: List[StructuredFact] = []
    accepted_identities: Set[Tuple[Any, ...]] = set()

    for cand in sorted_candidates:
        ident = structured_fact_identity(cand)
        if ident in accepted_identities:
            continue

        overlap = False
        for acc in accepted:
            if not (cand.end <= acc.start or cand.start >= acc.end):
                overlap = True
                break

        if not overlap:
            accepted.append(cand)
            accepted_identities.add(ident)

    return sorted(accepted, key=lambda f: (f.start, f.end, f.kind.value))


def extract_structured_facts(
    text: str,
    source: StructuredFactSource,
) -> Tuple[StructuredFact, ...]:
    """Extracts deterministic structured facts from raw text."""
    if not text or not isinstance(text, str):
        return ()

    all_facts: List[StructuredFact] = []
    for extractor in (
        _extract_time_ranges,
        _extract_dimensions,
        _extract_money,
        _extract_frequencies,
        _extract_dates,
        _extract_times,
        _extract_durations,
        _extract_percentages,
        _extract_measurements,
        _extract_counts,
    ):
        all_facts.extend(extractor(text, source))

    resolved = _resolve_overlaps(all_facts)
    return tuple(resolved)


