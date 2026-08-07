"""Unit tests for deterministic extractor correctness hardening."""

import unittest
from decimal import Decimal

from src.methods.tag_graph.ingestion.structured_extraction import (
    extract_structured_facts,
)
from src.methods.tag_graph.ingestion.structured_facts import (
    StructuredFactKind,
    StructuredFactSource,
)


class TestDeterministicCorrectnessHardening(unittest.TestCase):
    # 1. Object Boundary & Preposition Trimming for Count
    def test_1_count_object_boundary_preposition_trimming(self):
        text = "We are building 3 houses in the north sector."
        facts = extract_structured_facts(text, StructuredFactSource.USER)
        counts = [f for f in facts if f.kind == StructuredFactKind.COUNT]

        self.assertEqual(len(counts), 1)
        count = counts[0]
        self.assertEqual(count.normalized["value"], 3)
        self.assertEqual(count.normalized["object"], "house")
        self.assertEqual(count.evidence, "3 houses")

    # 2. Strict Integral Check for Count (No Truncation)
    def test_2_count_rejects_non_integral_quantities(self):
        text_float = "There are 3.5 houses planned."
        facts_float = extract_structured_facts(text_float, StructuredFactSource.USER)
        counts_float = [f for f in facts_float if f.kind == StructuredFactKind.COUNT]
        self.assertEqual(len(counts_float), 0)

        text_integral = "There are 3 houses planned."
        facts_integral = extract_structured_facts(text_integral, StructuredFactSource.USER)
        counts_integral = [f for f in facts_integral if f.kind == StructuredFactKind.COUNT]
        self.assertEqual(len(counts_integral), 1)
        self.assertEqual(counts_integral[0].normalized["value"], 3)

    # 3. Explicit Year Requirement for Date Extraction
    def test_3_date_requires_explicit_year(self):
        # January 15 without year must NOT emit a DATE fact
        text_no_year = "The annual appointment is January 15."
        facts_no_year = extract_structured_facts(text_no_year, StructuredFactSource.USER)
        dates_no_year = [f for f in facts_no_year if f.kind == StructuredFactKind.DATE]
        self.assertEqual(len(dates_no_year), 0)

        # January 15, 2026 WITH year must emit a DATE fact
        text_with_year = "The appointment is January 15, 2026."
        facts_with_year = extract_structured_facts(text_with_year, StructuredFactSource.USER)
        dates_with_year = [f for f in facts_with_year if f.kind == StructuredFactKind.DATE]
        self.assertEqual(len(dates_with_year), 1)
        d = dates_with_year[0]
        self.assertEqual(d.normalized["year"], 2026)
        self.assertEqual(d.normalized["month"], 1)
        self.assertEqual(d.normalized["day"], 15)

    # 4. Time Range Matching & Component Suppression
    def test_4_time_range_0800_to_1200_suppresses_component_times(self):
        text = "The shift runs from 08:00 to 12:00."
        facts = extract_structured_facts(text, StructuredFactSource.USER)

        ranges = [f for f in facts if f.kind == StructuredFactKind.TIME_RANGE]
        times = [f for f in facts if f.kind == StructuredFactKind.TIME]

        self.assertEqual(len(ranges), 1)
        self.assertEqual(len(times), 0)

        r = ranges[0]
        self.assertEqual(r.normalized["start_hour"], 8)
        self.assertEqual(r.normalized["start_minute"], 0)
        self.assertEqual(r.normalized["end_hour"], 12)
        self.assertEqual(r.normalized["end_minute"], 0)

    # 5. No Ambiguous Meridiem Propagation in Time Ranges
    def test_5_time_range_rejects_ambiguous_endpoint(self):
        # "8 to 12pm" has ambiguous start endpoint (bare 8) -> must reject range
        text_ambiguous = "The store is open 8 to 12pm."
        facts_ambiguous = extract_structured_facts(text_ambiguous, StructuredFactSource.USER)
        ranges_ambiguous = [f for f in facts_ambiguous if f.kind == StructuredFactKind.TIME_RANGE]
        self.assertEqual(len(ranges_ambiguous), 0)

        # "8am to 12pm" has explicit endpoints -> must accept range
        text_explicit = "The store is open 8am to 12pm."
        facts_explicit = extract_structured_facts(text_explicit, StructuredFactSource.USER)
        ranges_explicit = [f for f in facts_explicit if f.kind == StructuredFactKind.TIME_RANGE]
        self.assertEqual(len(ranges_explicit), 1)
        self.assertEqual(ranges_explicit[0].normalized["start_hour"], 8)
        self.assertEqual(ranges_explicit[0].normalized["end_hour"], 12)

    # 6. Currency Rendering Preservation
    def test_6_currency_rendering_preserves_euro_symbol(self):
        text_eur = "Membership costs €95 per month."
        facts_eur = extract_structured_facts(text_eur, StructuredFactSource.USER)
        money_eur = [f for f in facts_eur if f.kind == StructuredFactKind.MONEY]
        self.assertEqual(len(money_eur), 1)
        m_eur = money_eur[0]
        self.assertEqual(m_eur.normalized["currency"], "EUR")
        self.assertEqual(m_eur.content, "€95 per month")

        text_usd = "Membership costs $95 per month."
        facts_usd = extract_structured_facts(text_usd, StructuredFactSource.USER)
        money_usd = [f for f in facts_usd if f.kind == StructuredFactKind.MONEY]
        self.assertEqual(len(money_usd), 1)
        m_usd = money_usd[0]
        self.assertEqual(m_usd.normalized["currency"], "USD")
        self.assertEqual(m_usd.content, "$95 per month")

    # 7. Proper Unit Pluralization in Rendering
    def test_7_dimensions_rendering_pluralization(self):
        text = "The workbench top measures 4 feet by 8 feet."
        facts = extract_structured_facts(text, StructuredFactSource.USER)
        dims = [f for f in facts if f.kind == StructuredFactKind.DIMENSIONS]

        self.assertEqual(len(dims), 1)
        d = dims[0]
        self.assertEqual(d.normalized["unit"], "foot")
        self.assertEqual(d.content, "4 feet by 8 feet")


if __name__ == "__main__":
    unittest.main()
