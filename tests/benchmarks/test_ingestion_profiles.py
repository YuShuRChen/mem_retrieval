"""Behavior tests for BenchmarkIngestionProfile.prepare_ingestion()."""

from datetime import date, datetime
from types import MappingProxyType

import pytest

from src.benchmarks.contracts import BenchmarkCase, BenchmarkInteraction
from src.benchmarks.ingestion_profiles import LOCOMO_PROFILE, LONGMEMEVAL_PROFILE


def _case(benchmark: str) -> BenchmarkCase:
    return BenchmarkCase(
        benchmark=benchmark,
        case_id="case-1",
        display_name="case-1",
        interactions=(
            BenchmarkInteraction(
                interaction_id="turn-1",
                source_id="source-1",
                user_text="Hello",
                assistant_text="Hi",
                occurred_at=datetime(2026, 1, 1, 12, 0),
                note_date=date(2026, 1, 1),
                note_ordinal=1,
            ),
        ),
    )


def test_prepare_ingestion_resolves_mode_and_returns_source_identity():
    prepared = LONGMEMEVAL_PROFILE.prepare_ingestion(
        (_case("longmemeval"),),
        requested_rendering_mode=None,
        artifact_name_for=lambda case: case.case_id,
    )

    assert len(prepared.cases) == 1
    assert prepared.source_identity == {
        "rendering_mode": "default",
        "input_modality": "text",
        "note_identity_version": "role_aware_messages_v2",
    }


def test_prepare_ingestion_resolves_locomo_default_mode():
    prepared = LOCOMO_PROFILE.prepare_ingestion(
        (_case("locomo"),),
        requested_rendering_mode=None,
        artifact_name_for=lambda case: case.case_id,
    )

    assert prepared.source_identity["rendering_mode"] == "speaker_caption"
    assert prepared.source_identity["input_modality"] == "caption-augmented-text"


def test_prepared_source_identity_is_immutable():
    prepared = LONGMEMEVAL_PROFILE.prepare_ingestion(
        (_case("longmemeval"),),
        requested_rendering_mode=None,
        artifact_name_for=lambda case: case.case_id,
    )

    assert isinstance(prepared.source_identity, MappingProxyType)
    with pytest.raises(TypeError):
        prepared.source_identity["rendering_mode"] = "tampered"
