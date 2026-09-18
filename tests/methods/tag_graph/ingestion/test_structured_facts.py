"""Unit tests for Stage 1 structured fact contracts and normalization."""

import unittest
from dataclasses import FrozenInstanceError
from decimal import Decimal
from types import MappingProxyType

from src.methods.tag_graph.ingestion.structured_facts import (
    StructuredFact,
    StructuredFactKind,
    StructuredFactSource,
    normalize_currency,
    normalize_duration_unit,
    normalize_measurement_unit,
    normalize_number,
    normalize_number_word,
    normalize_period,
    normalize_time,
    render_structured_fact_content,
    structured_fact_identity,
    validate_structured_fact,
)


class TestStage1StructuredFacts(unittest.TestCase):
    def test_1_contract_immutability(self):
        fact = StructuredFact(
            kind=StructuredFactKind.MONEY,
            source=StructuredFactSource.USER,
            content="$95 monthly price",
            evidence="$95 per month",
            start=0,
            end=13,
            normalized=MappingProxyType({
                "amount": Decimal("95"),
                "currency": "USD",
                "period": "month",
            }),
        )
        with self.assertRaises((FrozenInstanceError, TypeError, AttributeError)):
            fact.kind = StructuredFactKind.COUNT

    def test_2_money_normalization(self):
        self.assertEqual(normalize_currency("$"), "USD")
        self.assertEqual(normalize_currency("usd"), "USD")
        self.assertEqual(normalize_currency("dollars"), "USD")
        self.assertEqual(normalize_number("$1,800"), Decimal("1800"))
        self.assertEqual(normalize_period("per month"), "month")

    def test_3_percent_normalization(self):
        self.assertEqual(normalize_number("50"), Decimal("50"))
        self.assertEqual(normalize_number(50.5), Decimal("50.5"))

    def test_4_number_words(self):
        self.assertEqual(normalize_number_word("three"), 3)
        self.assertEqual(normalize_number_word("ten"), 10)
        self.assertEqual(normalize_number_word("twenty-one"), 21)

    def test_5_unit_normalization(self):
        self.assertEqual(normalize_duration_unit("minutes"), "minute")
        self.assertEqual(normalize_duration_unit("hrs"), "hour")

        unit, dim = normalize_measurement_unit("feet")
        self.assertEqual(unit, "foot")
        self.assertEqual(dim, "length")

        unit, dim = normalize_measurement_unit("lbs")
        self.assertEqual(unit, "pound")
        self.assertEqual(dim, "mass")

    def test_6_time_normalization(self):
        self.assertEqual(normalize_time(8, 0, "am"), (8, 0))
        self.assertEqual(normalize_time(12, 0, "pm"), (12, 0))
        self.assertEqual(normalize_time(12, 0, "am"), (0, 0))
        self.assertEqual(normalize_time(8, 30, "PM"), (20, 30))

    def test_7_semantic_identity_equality_and_distinction(self):
        fact1 = StructuredFact(
            kind=StructuredFactKind.MONEY,
            source=StructuredFactSource.USER,
            content="$95 monthly price",
            evidence="$95 per month",
            start=0,
            end=13,
            normalized=MappingProxyType({
                "amount": Decimal("95"),
                "currency": "USD",
                "period": "month",
            }),
        )
        fact2 = StructuredFact(
            kind=StructuredFactKind.MONEY,
            source=StructuredFactSource.ASSISTANT,
            content="monthly cost 95 dollars",
            evidence="95 dollars per month",
            start=5,
            end=25,
            normalized=MappingProxyType({
                "amount": Decimal("95"),
                "currency": "USD",
                "period": "month",
            }),
        )
        self.assertEqual(structured_fact_identity(fact1), structured_fact_identity(fact2))

        # Different objects must differ
        count1 = StructuredFact(
            kind=StructuredFactKind.COUNT,
            source=StructuredFactSource.USER,
            content="3 houses",
            evidence="three houses",
            start=0,
            end=12,
            normalized=MappingProxyType({"value": 3, "object": "house"}),
        )
        count2 = StructuredFact(
            kind=StructuredFactKind.COUNT,
            source=StructuredFactSource.USER,
            content="3 bedrooms",
            evidence="three bedrooms",
            start=0,
            end=14,
            normalized=MappingProxyType({"value": 3, "object": "bedroom"}),
        )
        self.assertNotEqual(structured_fact_identity(count1), structured_fact_identity(count2))

        # Different periods must differ
        money_year = StructuredFact(
            kind=StructuredFactKind.MONEY,
            source=StructuredFactSource.USER,
            content="$95 per year",
            evidence="$95 per year",
            start=0,
            end=12,
            normalized=MappingProxyType({
                "amount": Decimal("95"),
                "currency": "USD",
                "period": "year",
            }),
        )
        self.assertNotEqual(structured_fact_identity(fact1), structured_fact_identity(money_year))

    def test_8_validation_failures(self):
        with self.assertRaises(ValueError):
            normalize_time(27, 0)
        with self.assertRaises(ValueError):
            normalize_time(8, 90)

        # Negative duration
        fact_neg = StructuredFact(
            kind=StructuredFactKind.DURATION,
            source=StructuredFactSource.USER,
            content="-3 minutes",
            evidence="-3 minutes",
            start=0,
            end=10,
            normalized=MappingProxyType({"value": Decimal("-3"), "unit": "minute"}),
        )
        with self.assertRaises(ValueError):
            validate_structured_fact(fact_neg)

        # Count without object
        fact_no_obj = StructuredFact(
            kind=StructuredFactKind.COUNT,
            source=StructuredFactSource.USER,
            content="3",
            evidence="3",
            start=0,
            end=1,
            normalized=MappingProxyType({"value": 3, "object": ""}),
        )
        with self.assertRaises(ValueError):
            validate_structured_fact(fact_no_obj)

        # Invalid span start >= end
        fact_bad_span = StructuredFact(
            kind=StructuredFactKind.PERCENTAGE,
            source=StructuredFactSource.USER,
            content="50%",
            evidence="50%",
            start=10,
            end=5,
            normalized=MappingProxyType({"value": Decimal("50")}),
        )
        with self.assertRaises(ValueError):
            validate_structured_fact(fact_bad_span)

    def test_stage_1_completion_criterion(self):
        fact = StructuredFact(
            kind=StructuredFactKind.MONEY,
            source=StructuredFactSource.USER,
            content="$95 monthly price",
            evidence="$95 per month",
            start=10,
            end=23,
            normalized=MappingProxyType({
                "amount": Decimal("95"),
                "currency": "USD",
                "period": "month",
            }),
        )

        validate_structured_fact(fact)

        self.assertEqual(
            structured_fact_identity(fact),
            (
                "money",
                Decimal("95"),
                "USD",
                "month",
            ),
        )


if __name__ == "__main__":
    unittest.main()
