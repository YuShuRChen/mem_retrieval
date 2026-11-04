from pathlib import Path
import pytest

from src.benchmarks.bootstrap import (
    available_builtin_benchmarks,
    get_builtin_adapter,
)
from src.benchmarks.adapter import BenchmarkAdapter

REPO_ROOT = Path(__file__).resolve().parent.parent.parent.parent
FIXTURES = {
    "atant": REPO_ROOT / "tests/fixtures/benchmarks/atant/minimal.jsonl",
    "locomo": REPO_ROOT / "tests/fixtures/benchmarks/locomo/minimal.json",
    "longmemeval": REPO_ROOT / "tests/fixtures/benchmarks/longmemeval/minimal.json",
}


@pytest.fixture(params=available_builtin_benchmarks())
def adapter_and_path(request):
    name = request.param
    adapter = get_builtin_adapter(name)
    fixture_path = FIXTURES[name]
    return adapter, fixture_path


def test_registered_adapters_inherit_benchmark_adapter():
    """All built-in benchmark adapters must inherit BenchmarkAdapter ABC."""
    for name in available_builtin_benchmarks():
        adapter = get_builtin_adapter(name)
        assert isinstance(adapter, BenchmarkAdapter), (
            f"Adapter '{name}' ({type(adapter).__name__}) must inherit BenchmarkAdapter"
        )


def test_all_adapters_reject_negative_limits(adapter_and_path):
    """Every registered adapter must reject limit < 0 with 'Limit must be non-negative'."""
    adapter, dataset_path = adapter_and_path

    with pytest.raises(ValueError, match="Limit must be non-negative"):
        adapter.load_cases(dataset_path, limit=-1)

    with pytest.raises(ValueError, match="Limit must be non-negative"):
        adapter.load_queries(dataset_path, limit=-1)


def test_all_adapters_handle_zero_limit(adapter_and_path):
    """Every registered adapter must return an empty list when limit == 0."""
    adapter, dataset_path = adapter_and_path

    assert list(adapter.load_cases(dataset_path, limit=0)) == []
    assert list(adapter.load_queries(dataset_path, limit=0)) == []


def test_all_adapters_produce_valid_output_case_names(adapter_and_path):
    """Every registered adapter must produce deterministic filesystem-safe case names."""
    adapter, dataset_path = adapter_and_path
    cases = adapter.load_cases(dataset_path, limit=1)
    assert len(cases) >= 1

    case_name = adapter.output_case_name(cases[0])
    assert isinstance(case_name, str)
    assert len(case_name) > 0
    assert "/" not in case_name
    assert "\\" not in case_name
    assert " " not in case_name


def test_result_metadata_characterization_locomo():
    """LoCoMo preserves its explicit selective metadata fields."""
    adapter = get_builtin_adapter("locomo")
    queries = adapter.load_queries(FIXTURES["locomo"], limit=1)
    meta = adapter.result_metadata(queries[0])

    expected_keys = {
        "question_category",
        "conversation_id",
        "session_references",
        "evidence_ids",
        "multimodal",
        "source_index",
        "adversarial_answer",
    }
    assert set(meta.keys()) == expected_keys


def test_result_metadata_characterization_atant():
    """ATANT preserves its explicit selective metadata fields."""
    adapter = get_builtin_adapter("atant")
    queries = adapter.load_queries(FIXTURES["atant"], limit=1)
    meta = adapter.result_metadata(queries[0])

    expected_keys = {
        "split",
        "story_name",
        "stress_category",
        "expected_substrings",
    }
    assert set(meta.keys()) == expected_keys


def test_result_metadata_characterization_longmemeval():
    """LongMemEval preserves its single-session / multi-session category."""
    adapter = get_builtin_adapter("longmemeval")
    queries = adapter.load_queries(FIXTURES["longmemeval"], limit=2)

    meta0 = adapter.result_metadata(queries[0])
    assert meta0.get("question_category") == "multi-session"

    meta1 = adapter.result_metadata(queries[1])
    assert meta1.get("question_category") == "single-session"
