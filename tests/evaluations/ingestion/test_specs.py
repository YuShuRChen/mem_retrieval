from types import MappingProxyType

import pytest

from src.evaluations.ingestion.specs import BenchmarkIngestionSpec


def test_spec_normalizes_benchmark_and_mode_lookup():
    runtime = object()
    spec = BenchmarkIngestionSpec(
        benchmark=" LongMemEval ",
        runtimes_by_mode={"FOUR-PASS": runtime},
    )

    assert spec.benchmark == "longmemeval"
    assert spec.get_runtime(" four-pass ") is runtime


def test_spec_rejects_unknown_mode_with_supported_modes():
    spec = BenchmarkIngestionSpec(
        benchmark="atant",
        runtimes_by_mode={"four-pass": object(), "legacy": object()},
    )

    with pytest.raises(
        ValueError,
        match=r"Unsupported ingestion mode 'other'.*four-pass, legacy",
    ):
        spec.get_runtime("other")


def test_spec_runtime_mapping_is_immutable():
    source = {"four-pass": object()}
    spec = BenchmarkIngestionSpec(
        benchmark="locomo",
        runtimes_by_mode=source,
    )
    source["legacy"] = object()

    assert isinstance(spec.runtimes_by_mode, MappingProxyType)
    assert "legacy" not in spec.runtimes_by_mode
    with pytest.raises(TypeError):
        spec.runtimes_by_mode["legacy"] = object()


@pytest.mark.parametrize(
    ("benchmark", "modes"),
    [
        ("", {"four-pass": object()}),
        ("longmemeval", {}),
        ("longmemeval", {"": object()}),
    ],
)
def test_spec_rejects_empty_names_and_modes(benchmark, modes):
    with pytest.raises(ValueError):
        BenchmarkIngestionSpec(
            benchmark=benchmark,
            runtimes_by_mode=modes,
        )
