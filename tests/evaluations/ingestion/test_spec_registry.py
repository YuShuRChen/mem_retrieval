import pytest

from src.evaluations.ingestion import spec_registry
from src.evaluations.ingestion.spec_registry import (
    get_ingestion_spec,
    register_ingestion_spec,
)
from src.evaluations.ingestion.specs import BenchmarkIngestionSpec
from src.evaluations.ingestion.builtin_specs import (
    register_builtin_ingestion_specs,
)


@pytest.fixture(autouse=True)
def isolated_registry(monkeypatch):
    monkeypatch.setattr(spec_registry, "_SPECS", {})


def _spec(name="longmemeval"):
    return BenchmarkIngestionSpec(
        benchmark=name,
        runtimes_by_mode={"four-pass": object()},
    )


def test_register_and_case_normalized_lookup():
    spec = _spec("LongMemEval")
    register_ingestion_spec(spec)

    assert get_ingestion_spec(" LONGMEMEVAL ") is spec


def test_duplicate_registration_is_rejected_without_replacement():
    first = _spec()
    register_ingestion_spec(first)

    with pytest.raises(ValueError, match="already registered"):
        register_ingestion_spec(_spec())

    assert get_ingestion_spec("longmemeval") is first


def test_unknown_benchmark_lists_available_specs():
    register_ingestion_spec(_spec("locomo"))

    with pytest.raises(
        ValueError,
        match=r"No ingestion specification.*Available benchmarks: locomo",
    ):
        get_ingestion_spec("unknown")


def test_builtin_registration_is_idempotent():
    register_builtin_ingestion_specs()
    first = get_ingestion_spec("atant")

    register_builtin_ingestion_specs()

    assert get_ingestion_spec("atant") is first


def test_builtin_registration_rejects_conflicting_spec():
    register_ingestion_spec(_spec("atant"))

    with pytest.raises(ValueError, match="Conflicting ingestion spec"):
        register_builtin_ingestion_specs()
