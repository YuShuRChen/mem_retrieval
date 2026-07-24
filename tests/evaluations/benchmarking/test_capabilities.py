import pytest

from src.evaluations.benchmarking.capabilities import (
    BenchmarkCapabilities,
    get_benchmark_capabilities,
)
from src.evaluations.benchmarking.evaluation_profiles import get_evaluation_profile


def test_longmemeval_capabilities_and_profile_are_unchanged():
    capabilities = get_benchmark_capabilities("longmemeval")
    profile = get_evaluation_profile("longmemeval")

    assert isinstance(capabilities, BenchmarkCapabilities)
    assert capabilities.ingestion_modes == ("four-pass",)
    assert capabilities.default_ingestion_mode == "four-pass"
    assert capabilities.rendering_modes == ("default",)
    assert capabilities.default_rendering_mode == "default"
    assert capabilities.supports_retrieval_evaluation is True
    assert capabilities.supports_answer_evaluation is True
    assert profile.retrieval_depth == 40
    assert profile.metric_cutoffs == (1, 3, 5)


def test_atant_capabilities_and_profile_are_unchanged():
    capabilities = get_benchmark_capabilities("atant")
    profile = get_evaluation_profile("atant")

    assert capabilities.ingestion_modes == ("four-pass", "legacy")
    assert capabilities.default_ingestion_mode == "four-pass"
    assert capabilities.rendering_modes == ("default",)
    assert capabilities.default_rendering_mode == "default"
    assert capabilities.supports_retrieval_evaluation is True
    assert capabilities.supports_answer_evaluation is False
    assert profile.retrieval_depth == 5
    assert profile.metric_cutoffs == (1, 3, 5)


def test_locomo_capabilities_and_profile_are_unchanged():
    capabilities = get_benchmark_capabilities("locomo")
    profile = get_evaluation_profile("locomo")

    assert capabilities.ingestion_modes == ("four-pass",)
    assert capabilities.default_ingestion_mode == "four-pass"
    assert capabilities.rendering_modes == (
        "raw_text",
        "speaker_text",
        "speaker_caption",
    )
    assert capabilities.default_rendering_mode == "speaker_caption"
    assert capabilities.supports_retrieval_evaluation is True
    assert capabilities.supports_answer_evaluation is False
    assert profile.retrieval_depth == 5
    assert profile.metric_cutoffs == (1, 3, 5)


def test_unknown_benchmark_capabilities_are_rejected():
    with pytest.raises(ValueError, match="Unknown benchmark"):
        get_benchmark_capabilities("unknown")
