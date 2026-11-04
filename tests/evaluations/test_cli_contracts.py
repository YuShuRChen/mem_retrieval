from pathlib import Path
import re

import pytest

from src.benchmarks.selection import CaseSelection, select_cases
from src.commands.ingestion_options import IngestionOptions
from src.ingestion.contracts import CacheMode
from src.benchmarks.contracts import BenchmarkCase
from src.ingestion.deferred_runtime import (
    DEFAULT_DEFERRED_BACKOFF_MULTIPLIER,
    DEFAULT_DEFERRED_INITIAL_WAIT_SECONDS,
    DEFAULT_DEFERRED_MAX_ATTEMPTS,
    DEFAULT_DEFERRED_MAX_WAIT_SECONDS,
)


def test_select_cases_basic():
    cases = [
        BenchmarkCase(benchmark="atant", case_id="1", display_name="A", interactions=()),
        BenchmarkCase(benchmark="atant", case_id="2", display_name="B", interactions=()),
        BenchmarkCase(benchmark="atant", case_id="3", display_name="C", interactions=()),
    ]
    
    # No slicing
    selection = CaseSelection()
    assert select_cases(cases, selection) == tuple(cases)

    # limit only
    selection = CaseSelection(limit=2)
    assert select_cases(cases, selection) == (cases[0], cases[1])

    # start_index only
    selection = CaseSelection(start_index=1)
    assert select_cases(cases, selection) == (cases[1], cases[2])

    # start and end index
    selection = CaseSelection(start_index=1, end_index=2)
    assert select_cases(cases, selection) == (cases[1],)

    # start, end and limit
    selection = CaseSelection(start_index=0, end_index=3, limit=1)
    assert select_cases(cases, selection) == (cases[0],)


def test_select_cases_supports_explicit_order_and_rejects_missing_ids():
    cases = [
        BenchmarkCase(
            benchmark="atant",
            case_id=f"case-{index}",
            display_name=str(index),
            interactions=(),
        )
        for index in range(4)
    ]

    selected = select_cases(
        cases,
        CaseSelection(case_ids=("case-3", "case-1")),
    )
    assert [case.case_id for case in selected] == ["case-3", "case-1"]

    with pytest.raises(ValueError, match="not found"):
        select_cases(cases, CaseSelection(case_ids=("missing",)))


def make_ingestion_options(**overrides):
    values = {
        "benchmark": "longmemeval",
        "dataset_path": Path("/dataset.json"),
        "output_root": Path("/output"),
        "split": None,
        "selection": CaseSelection(),
        "provider": "openai",
        "model": "test-model",
        "ingestion_mode": "four-pass",
        "cache_mode": CacheMode.DEFAULT,
        "provider_attempts": 3,
        "validation_attempts": 3,
        "case_attempts": 3,
        "api_keys": (),
        "workers": 8,
    }
    values.update(overrides)
    return IngestionOptions(**values)


def test_ingestion_options_no_explicit_keys_use_one_auth_slot():
    options = make_ingestion_options()

    assert options.explicit_api_key_count == 0
    assert options.authentication_slot_count == 1
    assert options.workers_per_key == 8
    assert options.total_workers == 8
    assert options.api_key is None


def test_ingestion_options_one_explicit_key():
    options = make_ingestion_options(api_keys=("KEY_A",))

    assert options.explicit_api_key_count == 1
    assert options.authentication_slot_count == 1
    assert options.total_workers == 8
    assert options.api_key == "KEY_A"


def test_ingestion_options_multiple_explicit_keys():
    options = make_ingestion_options(
        api_keys=("KEY_A", "KEY_B", "KEY_C"),
    )

    assert options.explicit_api_key_count == 3
    assert options.authentication_slot_count == 3
    assert options.workers_per_key == 8
    assert options.total_workers == 24
    assert options.api_key == "KEY_A"


def test_ingestion_options_one_worker_per_key():
    options = make_ingestion_options(
        api_keys=("KEY_A", "KEY_B", "KEY_C"),
        workers=1,
    )

    assert options.total_workers == 3


def test_ingestion_options_retry_failed_cases_default():
    options = make_ingestion_options()

    assert options.retry_failed_cases_until_complete is False


def test_ingestion_options_retry_failed_cases_enabled():
    options = make_ingestion_options(
        retry_failed_cases_until_complete=True,
    )

    assert options.retry_failed_cases_until_complete is True


def test_ingestion_options_deferred_timing_defaults():
    options = make_ingestion_options()

    assert (
        options.deferred_initial_wait_seconds
        == DEFAULT_DEFERRED_INITIAL_WAIT_SECONDS
    )
    assert (
        options.deferred_backoff_multiplier
        == DEFAULT_DEFERRED_BACKOFF_MULTIPLIER
    )
    assert (
        options.deferred_max_wait_seconds
        == DEFAULT_DEFERRED_MAX_WAIT_SECONDS
    )
    assert options.deferred_max_attempts == DEFAULT_DEFERRED_MAX_ATTEMPTS


def test_ingestion_options_accepts_custom_deferred_timing():
    options = make_ingestion_options(
        retry_failed_cases_until_complete=True,
        deferred_initial_wait_seconds=30,
        deferred_backoff_multiplier=1.5,
        deferred_max_wait_seconds=180,
        deferred_max_attempts=5,
    )

    assert options.deferred_initial_wait_seconds == 30
    assert options.deferred_backoff_multiplier == 1.5
    assert options.deferred_max_wait_seconds == 180
    assert options.deferred_max_attempts == 5


@pytest.mark.parametrize(
    "overrides",
    [
        {"deferred_initial_wait_seconds": -1},
        {"deferred_backoff_multiplier": 0.5},
        {
            "deferred_initial_wait_seconds": 10,
            "deferred_max_wait_seconds": 5,
        },
        {"deferred_initial_wait_seconds": float("nan")},
        {"deferred_max_wait_seconds": float("inf")},
        {"deferred_backoff_multiplier": True},
        {"deferred_max_attempts": 0},
        {"deferred_max_attempts": True},
    ],
)
def test_ingestion_options_rejects_invalid_deferred_timing(overrides):
    with pytest.raises((TypeError, ValueError)):
        make_ingestion_options(
            retry_failed_cases_until_complete=True,
            **overrides,
        )


def test_ingestion_options_allows_unbounded_deferred_retries():
    options = make_ingestion_options(
        retry_failed_cases_until_complete=True,
        deferred_max_attempts=None,
    )

    assert options.deferred_max_attempts is None


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("deferred_initial_wait_seconds", 30),
        ("deferred_backoff_multiplier", 1.5),
        ("deferred_max_wait_seconds", 300),
        ("deferred_max_attempts", 5),
    ],
)
def test_custom_deferred_timing_requires_retry_mode(field, value):
    with pytest.raises(
        ValueError,
        match="require retry_failed_cases_until_complete=True",
    ):
        make_ingestion_options(**{field: value})


@pytest.mark.parametrize("value", [1, 0, None, "true"])
def test_ingestion_options_rejects_non_boolean_retry_mode(value):
    with pytest.raises(TypeError, match="must be a boolean"):
        make_ingestion_options(
            retry_failed_cases_until_complete=value,
        )


def test_ingestion_options_normalize_programmatic_key_whitespace():
    options = make_ingestion_options(api_keys=(" KEY_A ", "KEY_B"))

    assert options.api_keys == ("KEY_A", "KEY_B")


def test_ingestion_options_repr_does_not_expose_api_keys():
    options = make_ingestion_options(
        api_keys=("SECRET_OPTIONS_ALPHA", "SECRET_OPTIONS_BETA"),
    )

    representation = repr(options)

    assert "SECRET_OPTIONS_ALPHA" not in representation
    assert "SECRET_OPTIONS_BETA" not in representation
    assert "api_keys=" not in representation


def test_ingestion_options_reject_bare_string_api_keys():
    with pytest.raises(
        TypeError,
        match="api_keys must be a sequence of complete key strings",
    ):
        make_ingestion_options(api_keys="SECRET_KEY")


@pytest.mark.parametrize("workers", [0, -1])
def test_ingestion_options_reject_invalid_workers(workers):
    with pytest.raises(ValueError, match="workers must be at least 1"):
        make_ingestion_options(workers=workers)


@pytest.mark.parametrize(
    "api_keys",
    [
        ("",),
        ("   ",),
        ("KEY_A", ""),
        ("KEY_A", None),
    ],
)
def test_ingestion_options_reject_invalid_programmatic_keys(api_keys):
    with pytest.raises(ValueError) as raised:
        make_ingestion_options(api_keys=api_keys)

    assert str(raised.value) == "API keys must be non-empty strings."
    assert "KEY_A" not in str(raised.value)


def test_ingestion_options_preserve_duplicate_keys_as_slots():
    options = make_ingestion_options(
        api_keys=("KEY_A", "KEY_A"),
        workers=2,
    )

    assert options.api_keys == ("KEY_A", "KEY_A")
    assert options.authentication_slot_count == 2
    assert options.total_workers == 4


def test_worker_multiplication_is_owned_by_contract_and_client_provider():
    evaluations_root = Path(__file__).parents[2] / "src"
    multiplication = re.compile(
        r"(?:workers[^\n]*len\([^\n]*api_keys|"
        r"len\([^\n]*api_keys[^\n]*workers|"
        r"workers_per_key\s*\*\s*self\.authentication_slot_count)"
    )
    matches = []
    for path in evaluations_root.rglob("*.py"):
        if multiplication.search(path.read_text(encoding="utf-8")):
            matches.append(path.relative_to(evaluations_root).as_posix())

    assert sorted(matches) == [
        "commands/ingestion_options.py",
        "ingestion/llm_clients.py",
    ]
