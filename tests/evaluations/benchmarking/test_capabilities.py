import pytest

from src.benchmarks.capabilities import (
    BenchmarkCapabilities,
    get_benchmark_capabilities,
)
from src.commands.ingest_benchmark import (
    get_default_ingestion_method,
    get_supported_ingestion_methods,
)
from src.benchmarks.ingestion_builtins import (
    build_builtin_ingestion_profile_registry,
)
from src.evaluations.benchmarking.evaluation_profiles import get_evaluation_profile


def test_longmemeval_capabilities_and_profile_are_unchanged():
    capabilities = get_benchmark_capabilities("longmemeval")
    profile = get_evaluation_profile("longmemeval")
    ingestion_profile = build_builtin_ingestion_profile_registry().get(
        "longmemeval"
    )

    assert isinstance(capabilities, BenchmarkCapabilities)
    assert get_supported_ingestion_methods("longmemeval") == ("four-pass",)
    assert get_default_ingestion_method("longmemeval") == "four-pass"
    assert ingestion_profile.supported_rendering_modes == ("default",)
    assert ingestion_profile.default_rendering_mode == "default"
    assert capabilities.supports_retrieval_evaluation is True
    assert capabilities.supports_answer_evaluation is True
    assert profile.retrieval_depth == 40
    assert profile.metric_cutoffs == (1, 3, 5)


def test_atant_capabilities_and_profile_are_unchanged():
    capabilities = get_benchmark_capabilities("atant")
    profile = get_evaluation_profile("atant")
    ingestion_profile = build_builtin_ingestion_profile_registry().get(
        "atant"
    )

    assert get_supported_ingestion_methods("atant") == ("four-pass",)
    assert get_default_ingestion_method("atant") == "four-pass"
    assert ingestion_profile.supported_rendering_modes == ("default",)
    assert ingestion_profile.default_rendering_mode == "default"
    assert capabilities.supports_retrieval_evaluation is True
    assert capabilities.supports_answer_evaluation is True
    assert profile.retrieval_depth == 5
    assert profile.metric_cutoffs == (1, 3, 5)


def test_locomo_capabilities_and_profile_are_unchanged():
    capabilities = get_benchmark_capabilities("locomo")
    profile = get_evaluation_profile("locomo")
    ingestion_profile = build_builtin_ingestion_profile_registry().get(
        "locomo"
    )

    assert get_supported_ingestion_methods("locomo") == ("four-pass",)
    assert get_default_ingestion_method("locomo") == "four-pass"
    assert ingestion_profile.supported_rendering_modes == (
        "raw_text",
        "speaker_text",
        "speaker_caption",
    )
    assert ingestion_profile.default_rendering_mode == "speaker_caption"
    assert capabilities.supports_retrieval_evaluation is True
    assert capabilities.supports_answer_evaluation is True
    assert "captions" in capabilities.limitations[0].lower()
    assert profile.retrieval_depth == 5
    assert profile.metric_cutoffs == (1, 3, 5)


def test_unknown_benchmark_capabilities_are_rejected():
    with pytest.raises(ValueError, match="Unknown benchmark"):
        get_benchmark_capabilities("unknown")
    with pytest.raises(ValueError, match="compatibility is registered"):
        get_supported_ingestion_methods("unknown")
    with pytest.raises(ValueError, match="default ingestion method"):
        get_default_ingestion_method("unknown")
