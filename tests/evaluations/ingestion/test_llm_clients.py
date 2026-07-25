import threading
import time
from dataclasses import dataclass
from pathlib import Path

import pytest

from src.evaluations.cli_contracts import (
    CacheMode,
    CaseSelection,
    IngestionOptions,
)
from src.evaluations.ingestion.llm_clients import WorkerLLMClients
from src.evaluations.ingestion.concurrent_runtime import (
    run_cases_concurrently,
)
from src.evaluations.benchmarking.contracts import IngestionCaseResult


@dataclass(frozen=True)
class FakeClient:
    marker: int


def make_clients(api_keys=(), workers_per_key=3):
    created = []

    def create_client(api_key):
        created.append(api_key)
        return FakeClient(marker=len(created))

    clients = WorkerLLMClients(
        api_keys=api_keys,
        workers_per_key=workers_per_key,
        create_client=create_client,
    )
    return clients, created


def make_options(*, api_keys=(), workers=3):
    return IngestionOptions(
        benchmark="longmemeval",
        dataset_path=Path("/dataset.json"),
        output_root=Path("/output"),
        split=None,
        selection=CaseSelection(),
        provider="openai",
        model="test-model",
        ingestion_mode="four-pass",
        cache_mode=CacheMode.DEFAULT,
        provider_attempts=3,
        validation_attempts=3,
        case_attempts=3,
        api_keys=api_keys,
        workers=workers,
    )


def test_no_explicit_keys_create_one_default_auth_client_per_worker():
    clients, created = make_clients(workers_per_key=3)

    results = [clients.get(worker_id) for worker_id in range(3)]

    assert clients.authentication_slot_count == 1
    assert clients.total_workers == 3
    assert created == [None, None, None]
    assert len({id(client) for client in results}) == 3


def test_one_key_creates_distinct_clients_for_each_worker():
    clients, created = make_clients(("KEY_A",), workers_per_key=3)

    worker_zero = clients.get(0)
    worker_one = clients.get(1)
    clients.get(2)

    assert created == ["KEY_A", "KEY_A", "KEY_A"]
    assert worker_zero is not worker_one


def test_multiple_keys_map_contiguous_workers_to_slots():
    clients, created = make_clients(("KEY_A", "KEY_B"), workers_per_key=3)

    for worker_id in range(clients.total_workers):
        clients.get(worker_id)

    assert clients.total_workers == 6
    assert [
        clients.authentication_slot_for_worker(worker_id)
        for worker_id in range(6)
    ] == [0, 0, 0, 1, 1, 1]
    assert created == ["KEY_A"] * 3 + ["KEY_B"] * 3


def test_client_is_reused_for_worker():
    clients, created = make_clients(("KEY_A",))

    first = clients.get(2)
    second = clients.get(2)

    assert first is second
    assert created == ["KEY_A"]


def test_concurrent_get_for_same_worker_constructs_once():
    create_started = threading.Barrier(8)
    release_create = threading.Event()
    created = []

    def create_client(_api_key):
        created.append(object())
        release_create.wait(timeout=2)
        return created[-1]

    clients = WorkerLLMClients(
        api_keys=("KEY_A",),
        workers_per_key=1,
        create_client=create_client,
    )
    results = []

    def get_client():
        create_started.wait(timeout=2)
        results.append(clients.get(0))

    threads = [threading.Thread(target=get_client) for _ in range(8)]
    for thread in threads:
        thread.start()
    release_create.set()
    for thread in threads:
        thread.join(timeout=2)

    assert len(created) == 1
    assert len(results) == 8
    assert all(client is results[0] for client in results)


@pytest.mark.parametrize("worker_id", [-1, 6, 7])
def test_out_of_range_worker_ids_are_rejected_without_keys(worker_id):
    clients, _created = make_clients(
        ("SECRET_ALPHA", "SECRET_BETA"),
        workers_per_key=3,
    )

    with pytest.raises(ValueError) as raised:
        clients.get(worker_id)

    message = str(raised.value)
    assert f"Worker ID {worker_id}" in message
    assert "SECRET_ALPHA" not in message
    assert "SECRET_BETA" not in message


@pytest.mark.parametrize("worker_id", ["0", 1.0, None, True])
def test_non_integer_worker_ids_are_rejected(worker_id):
    clients, _created = make_clients(("SECRET_ALPHA",))

    with pytest.raises(TypeError) as raised:
        clients.get(worker_id)

    assert str(raised.value) == "Worker ID must be an integer."
    assert "SECRET_ALPHA" not in str(raised.value)


def test_duplicate_keys_remain_distinct_authentication_slots():
    clients, created = make_clients(("KEY_A", "KEY_A"), workers_per_key=2)

    for worker_id in range(4):
        clients.get(worker_id)

    assert clients.authentication_slot_count == 2
    assert clients.total_workers == 4
    assert created == ["KEY_A"] * 4


@pytest.mark.parametrize(
    "api_keys",
    [("",), ("   ",), ("SECRET_ALPHA", "")],
)
def test_constructor_rejects_invalid_keys_without_secret_exposure(api_keys):
    with pytest.raises(ValueError) as raised:
        WorkerLLMClients(
            api_keys=api_keys,
            workers_per_key=1,
            create_client=lambda _key: object(),
        )

    assert str(raised.value) == "API keys must be non-empty strings."
    assert "SECRET_ALPHA" not in str(raised.value)


def test_constructor_rejects_bare_string_api_keys():
    with pytest.raises(
        TypeError,
        match="api_keys must be a sequence of complete key strings",
    ) as raised:
        WorkerLLMClients(
            api_keys="SECRET_ALPHA",
            workers_per_key=1,
            create_client=lambda _key: object(),
        )

    assert "SECRET_ALPHA" not in str(raised.value)


@pytest.mark.parametrize("workers_per_key", [0, -1])
def test_constructor_rejects_invalid_worker_count(workers_per_key):
    with pytest.raises(ValueError, match="workers_per_key must be at least 1"):
        WorkerLLMClients(
            api_keys=("SECRET_ALPHA",),
            workers_per_key=workers_per_key,
            create_client=lambda _key: object(),
        )


def test_repr_contains_capacity_but_not_secrets():
    clients, _created = make_clients(
        ("SECRET_ALPHA", "SECRET_BETA"),
        workers_per_key=2,
    )

    representation = repr(clients)

    assert "authentication_slots=2" in representation
    assert "workers_per_key=2" in representation
    assert "total_workers=4" in representation
    assert "SECRET_ALPHA" not in representation
    assert "SECRET_BETA" not in representation


@pytest.mark.parametrize(
    ("api_keys", "workers"),
    [
        ((), 3),
        (("KEY_A",), 3),
        (("KEY_A", "KEY_B"), 3),
    ],
)
def test_capacity_matches_ingestion_options(api_keys, workers):
    options = make_options(api_keys=api_keys, workers=workers)
    clients, _created = make_clients(
        api_keys,
        workers_per_key=workers,
    )

    assert options.authentication_slot_count == clients.authentication_slot_count
    assert options.total_workers == clients.total_workers


def test_module_is_benchmark_neutral():
    source = (
        Path(__file__).parents[3]
        / "src/evaluations/ingestion/llm_clients.py"
    ).read_text(encoding="utf-8")

    assert "src.evaluations.benchmarks" not in source
    assert "_runtime" not in source


def test_multi_key_clients_follow_dynamic_worker_scheduling(tmp_path):
    clients, created = make_clients(
        ("KEY_A", "KEY_B"),
        workers_per_key=2,
    )
    initial_workers_started = threading.Barrier(4)
    release_slow_workers = threading.Event()
    observations = []
    lock = threading.Lock()

    def run_case(case, _index, _total, worker_id):
        client = clients.get(worker_id)
        with lock:
            observations.append(
                (
                    case,
                    worker_id,
                    id(client),
                    clients.authentication_slot_for_worker(worker_id),
                )
            )
        if case in (0, 1, 2, 3):
            initial_workers_started.wait(timeout=2)
        if case in (1, 2, 3):
            release_slow_workers.wait(timeout=2)
        elif case == 7:
            release_slow_workers.set()
        return IngestionCaseResult(
            benchmark="test",
            case_id=str(case),
            output_dir=tmp_path / str(case),
            processed_count=1,
        )

    outcome = run_cases_concurrently(
        list(range(8)),
        run_case=run_case,
        max_workers=clients.total_workers,
        metrics={},
    )

    assert [result.case_id for result in outcome.successful_results] == [
        str(case) for case in range(8)
    ]
    assert {worker_id for _, worker_id, _, _ in observations} == {
        0, 1, 2, 3
    }
    identities_by_worker = {}
    for _case, worker_id, client_identity, slot in observations:
        identities_by_worker.setdefault(worker_id, set()).add(client_identity)
        assert slot == worker_id // 2
    assert all(
        len(identities) == 1
        for identities in identities_by_worker.values()
    )
    assert created.count("KEY_A") == 2
    assert created.count("KEY_B") == 2
    public_surfaces = (
        repr(clients),
        repr(outcome.summary),
        repr(observations),
    )
    assert all(
        key not in surface
        for key in ("KEY_A", "KEY_B")
        for surface in public_surfaces
    )


def test_unused_worker_slots_do_not_construct_clients(tmp_path):
    clients, created = make_clients(
        ("KEY_A", "KEY_B"),
        workers_per_key=8,
    )
    cases_started = threading.Barrier(3)

    def run_case(case, _index, _total, worker_id):
        clients.get(worker_id)
        cases_started.wait(timeout=2)
        time.sleep(0.01)
        return IngestionCaseResult(
            benchmark="test",
            case_id=str(case),
            output_dir=tmp_path / str(case),
            processed_count=1,
        )

    outcome = run_cases_concurrently(
        ["a", "b", "c"],
        run_case=run_case,
        max_workers=clients.total_workers,
        metrics={},
    )

    assert len(created) == 3
    assert [result.case_id for result in outcome.successful_results] == [
        "a", "b", "c"
    ]
