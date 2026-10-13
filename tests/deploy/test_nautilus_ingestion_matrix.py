from __future__ import annotations

import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from deploy.nautilus.ingestion import prepare_benchmarks as preparation_module
from deploy.nautilus.ingestion.progress_state import (
    TaskStatusStore,
    mark_process_exit,
    read_status,
)
from deploy.nautilus.ingestion.prepare_benchmarks import (
    BenchmarkPreparationError,
    prepare_selected_benchmarks,
)
from deploy.nautilus.ingestion.run_ingestion import build_options
from deploy.nautilus.ingestion.run_ingestion import StructuredIngestionOutput
from deploy.nautilus.ingestion.run_matrix import (
    MatrixSupervisor,
    RunConfigError,
    load_run_config,
    main as run_matrix_main,
    make_run_id,
    render_dashboard,
    validate_provider_environment,
    write_resolved_config,
)
from src.benchmarks.contracts import BenchmarkCase
from src.ingestion.results import CaseRunSummary
from src.ingestion.errors import CaseNeedsInterventionError
from src.ingestion.progress import StandardIngestionProgressReporter


REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
DEPLOY_ROOT = REPOSITORY_ROOT / "deploy" / "nautilus" / "ingestion"
DEFAULT_CONFIG = DEPLOY_ROOT / "run-config.yaml"
LONGMEMEVAL_CONFIG = DEPLOY_ROOT / "run-config-longmemeval.yaml"
LONGMEMEVAL_FAST_CONFIG = DEPLOY_ROOT / "run-config-longmemeval-fast.yaml"
LONGMEMEVAL_ROLE_AWARE_CONFIG = (
    DEPLOY_ROOT / "run-config-longmemeval-role-aware.yaml"
)


def _mutated_config(tmp_path: Path, mutate) -> Path:
    payload = yaml.safe_load(DEFAULT_CONFIG.read_text(encoding="utf-8"))
    mutate(payload)
    path = tmp_path / "run-config.yaml"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    return path


def test_default_run_config_expands_the_three_model_matrix() -> None:
    config = load_run_config(DEFAULT_CONFIG)

    assert [task.task_id for task in config.tasks] == [
        "locomo--gpt-oss",
        "locomo--gemma",
        "locomo--qwen3-small",
    ]
    assert [task.output_relative_root for task in config.tasks] == [
        "locomo/locomo10/tag_graph/openai/gpt-oss",
        "locomo/locomo10/tag_graph/openai/gemma",
        "locomo/locomo10/tag_graph/openai/qwen3-small",
    ]
    assert [task.api_key_slots for task in config.tasks] == [
        (1, 2),
        (3, 4),
        (5, 6),
    ]
    assert [task.workers_per_key for task in config.tasks] == [8, 4, 4]
    assert [task.provider_workers for task in config.tasks] == [16, 8, 8]
    assert [task.request_concurrency_initial_limit for task in config.tasks] == [6, 8, 8]
    assert [task.request_concurrency_max_limit for task in config.tasks] == [16, 8, 8]
    assert [task.limit for task in config.tasks] == [10, 10, 10]
    assert [benchmark.name for benchmark in config.selected_benchmarks] == ["locomo"]
    assert config.max_parallel_runs == 3
    assert config.max_total_provider_workers is None
    assert config.benchmark_execution == "per_model_sequential"
    assert config.continue_after_benchmark_failure is True
    assert config.ingestion["deferred_max_attempts"] is None


def test_primary_run_config_expands_cleaned_and_atant_per_model_phases() -> None:
    config = load_run_config(LONGMEMEVAL_CONFIG)

    assert [benchmark.name for benchmark in config.selected_benchmarks] == [
        "longmemeval_s_cleaned",
        "atant",
    ]
    assert [benchmark.ingestion_benchmark for benchmark in config.selected_benchmarks] == [
        "longmemeval",
        "atant",
    ]
    atant = config.selected_benchmarks[1]
    assert atant.dataset_relative_path == "atant-corpus.jsonl"
    assert atant.limit == 250
    assert [task.task_id for task in config.tasks] == [
        "longmemeval_s_cleaned--gpt-oss",
        "longmemeval_s_cleaned--gemma",
        "longmemeval_s_cleaned--qwen3-small",
        "atant--gpt-oss",
        "atant--gemma",
        "atant--qwen3-small",
    ]
    assert [task.ingestion_benchmark for task in config.tasks] == [
        "longmemeval",
        "longmemeval",
        "longmemeval",
        "atant",
        "atant",
        "atant",
    ]
    assert [task.limit for task in config.tasks] == [500, 500, 500, 250, 250, 250]
    cleaned_gpt_oss, cleaned_gemma, cleaned_qwen = config.tasks[:3]
    assert cleaned_gpt_oss.provider_workers == 16
    assert cleaned_gpt_oss.request_concurrency_initial_limit == 6
    assert cleaned_gpt_oss.request_concurrency_max_limit == 16
    assert cleaned_gemma.provider_workers == 8
    assert cleaned_gemma.request_concurrency_max_limit == 8
    assert cleaned_qwen.provider_workers == 12
    assert cleaned_qwen.request_concurrency_initial_limit == 8
    assert cleaned_qwen.request_concurrency_max_limit == 12
    assert config.benchmark_execution == "per_model_sequential"
    assert config.max_parallel_runs == 3
    assert config.ingestion["deferred_max_attempts"] is None


def test_longmemeval_fast_config_isolates_fast_models_and_qwen_trial() -> None:
    config = load_run_config(LONGMEMEVAL_FAST_CONFIG)

    assert [task.task_id for task in config.tasks] == [
        "longmemeval_s_cleaned--gemma",
        "longmemeval_s_cleaned--qwen3-small",
        "longmemeval_oracle--gemma",
        "longmemeval_oracle--qwen3-small",
    ]
    cleaned_gemma, cleaned_qwen = config.tasks[:2]
    assert config.ingestion["deferred_max_attempts"] is None
    assert cleaned_gemma.request_prompt_bytes_per_token == 2.0
    assert cleaned_gemma.request_concurrency_max_limit == 8
    assert cleaned_qwen.request_prompt_bytes_per_token == 1.0
    assert cleaned_qwen.provider_workers == 12
    assert cleaned_qwen.request_concurrency_initial_limit == 8
    assert cleaned_qwen.request_concurrency_max_limit == 12
    assert config.max_parallel_runs == 2


@pytest.mark.parametrize(
    "mutate,match",
    [
        (
            lambda payload: payload["provider_catalog"]["openai"].update(
                api_key_slots=[1, 1]
            ),
            "must be unique and ascending",
        ),
        (
            lambda payload: payload["benchmark_catalog"]["locomo"].update(
                output_name="../escape"
            ),
            "safe relative path",
        ),
        (
            lambda payload: payload["run"].update(max_total_provider_workers=1),
            "above the global limit",
        ),
        (
            lambda payload: payload["model_catalog"]["gpt-oss"].update(
                provider="../openai"
            ),
            "must contain only lowercase letters",
        ),
        (
            lambda payload: payload["model_catalog"]["gpt-oss"].update(
                provider="missing-provider"
            ),
            "is not defined in provider_catalog",
        ),
        (
            lambda payload: payload["model_catalog"]["gpt-oss"][
                "request_limiter"
            ].update(max_limit=17),
            "exceeds configured workers",
        ),
        (
            lambda payload: payload["model_catalog"]["gemma"][
                "request_limiter"
            ].update(prompt_bytes_per_token=0.5),
            "must be at least one",
        ),
        (
            lambda payload: payload["selection"]["models"].append("gpt-oss"),
            "Duplicate selected model",
        ),
        (
            lambda payload: payload["selection"]["benchmarks"].append(
                {"name": "missing", "limit": 1}
            ),
            "not in the catalog",
        ),
        (
            lambda payload: payload["benchmark_catalog"]["longmemeval"][
                "source"
            ].update(checkout_path="benchmark/locomo"),
            "Duplicate benchmark checkout path",
        ),
        (
            lambda payload: payload["ingestion"].update(
                deferred_max_attempts=None,
                retry_failed_cases_until_complete=False,
            ),
            "may be null only",
        ),
    ],
)
def test_run_config_rejects_unsafe_or_oversubscribed_values(
    tmp_path: Path,
    mutate,
    match: str,
) -> None:
    path = _mutated_config(tmp_path, mutate)

    with pytest.raises(RunConfigError, match=match):
        load_run_config(path)


def test_runtime_key_validation_is_separate_from_static_config_validation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = load_run_config(DEFAULT_CONFIG)
    for slot in range(1, 7):
        monkeypatch.delenv(f"OPENAI_API_KEY_{slot}", raising=False)

    with pytest.raises(RunConfigError, match="missing configured openai API key slots"):
        validate_provider_environment(config)

    for slot in range(1, 7):
        monkeypatch.setenv(f"OPENAI_API_KEY_{slot}", f"secret-{slot}")
    validate_provider_environment(config)


def test_validate_only_does_not_require_prepared_benchmark_files(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    path = _mutated_config(
        tmp_path,
        lambda payload: payload["benchmark_catalog"]["locomo"]["source"].update(
            checkout_path="benchmark/not-prepared"
        ),
    )

    assert run_matrix_main(["--config", str(path), "--validate-only"]) == 0
    assert run_matrix_main(["--config", str(path)]) == 1
    assert "Dataset does not exist" in capsys.readouterr().err


def test_inactive_catalog_models_may_reuse_selected_key_slots(
    tmp_path: Path,
) -> None:
    def add_inactive_model(payload) -> None:
        payload["model_catalog"]["inactive-model"] = {
            "provider": "openai",
            "api_key_slots": [1],
            "workers_per_key": 1,
            "request_limiter": {
                "initial_limit": 1,
                "max_limit": 1,
                "context_token_budget": 1,
                "prompt_bytes_per_token": 1.0,
                "increase_after_successes": 1,
                "decrease_cooldown_seconds": 1,
            },
            "context_limit": 65536,
            "output_limit": 32768,
        }

    config = load_run_config(_mutated_config(tmp_path, add_inactive_model))

    assert [task.model for task in config.tasks] == [
        "gpt-oss",
        "gemma",
        "qwen3-small",
    ]


def test_resolved_worker_options_use_model_specific_key_slots_and_workers(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = load_run_config(DEFAULT_CONFIG)
    resolved = tmp_path / "resolved.json"
    write_resolved_config(
        resolved,
        config=config,
        run_id="run-1",
        data_repo_root=tmp_path / "data",
    )
    payload = json.loads(resolved.read_text(encoding="utf-8"))
    assert set(payload) == {
        "schema_version",
        "run_id",
        "data_repo_root",
        "run",
        "ingestion",
        "selected_benchmarks",
        "tasks",
    }
    assert payload["selected_benchmarks"] == [
            {
                "name": "locomo",
                "ingestion_benchmark": "locomo",
                "limit": 10,
            "dataset": "benchmark/locomo/data/locomo10.json",
            "dataset_relative_path": "data/locomo10.json",
            "output_name": "locomo/locomo10/tag_graph",
            "source": {
                "type": "git",
                "repository": "https://github.com/snap-research/locomo.git",
                "revision": "3eb6f2c585f5e1699204e3c3bdf7adc5c28cb376",
                "checkout_path": "benchmark/locomo",
            },
        }
    ]
    assert len(payload["tasks"]) == 3
    task = config.tasks[1]
    for slot in range(1, 7):
        monkeypatch.setenv(f"OPENAI_API_KEY_{slot}", f"shared-key-{slot}")

    options, runtime_options = build_options(payload=payload, task=task)

    assert options.api_keys == ("shared-key-3", "shared-key-4")
    assert options.workers == 4
    assert options.request_concurrency_initial_limit == 8
    assert options.request_concurrency_max_limit == 8
    assert options.request_context_token_budget == 91750
    assert options.request_prompt_bytes_per_token == 2.0
    assert options.model_context_limit == 65536
    assert options.model_output_limit == 32768
    assert options.output_root == (
        tmp_path / "data/locomo/locomo10/tag_graph/openai/gemma"
    )
    assert runtime_options["request_timeout_seconds"] == 120


def test_task_status_is_atomic_current_run_state_and_repairs_early_exit(
    tmp_path: Path,
) -> None:
    path = tmp_path / "status" / "locomo--gemma.json"
    store = TaskStatusStore(
        path,
        run_id="run-1",
        task_id="locomo--gemma",
        benchmark="locomo",
        provider="openai",
        model="gemma",
    )
    store.run_started(total=10)
    store.worker_status(
        1,
        active=True,
        detail="[2/10] locomo-2 · S1/2 T3/8 · P2/4 Assist LIVE · A1/3 · V0/2 · 04:12",
    )
    store.case_started(case_id="case-1")
    store.case_started(case_id="case-1")
    store.case_started(case_id="case-2")
    store.case_settled(case_id="case-1", succeeded=True)
    store.deferred_queue_updated(2)
    store.request_limiter_status(
        sequence=1,
        current_limit=6,
        max_limit=16,
        active_requests=4,
        active_context_tokens=20000,
        context_token_budget=45875,
    )

    state = read_status(path)
    assert state["status"] == "running"
    assert state["total"] == state["selected"] == 10
    assert state["succeeded"] == state["finished"] == 1
    assert state["failed"] == 0
    assert state["in_progress"] == 1
    assert state["active_workers"] == [
        {
            "worker_id": 1,
            "detail": (
                "[2/10] locomo-2 · S1/2 T3/8 · P2/4 Assist LIVE · "
                "A1/3 · V0/2 · 04:12"
            ),
        }
    ]
    assert state["deferred"] == 2
    assert state["started"] == 2
    assert state["request_limiter"] == {
        "current_limit": 6,
        "max_limit": 16,
        "active_requests": 4,
        "active_context_tokens": 20000,
        "context_token_budget": 45875,
        "successful_requests": 0,
        "overload_events": 0,
        "transport_failure_events": 0,
        "limit_increases": 0,
        "limit_decreases": 0,
        "last_adjustment": None,
    }
    assert not list(path.parent.glob("*.tmp"))

    assert mark_process_exit(path, exit_code=17) is False
    repaired = read_status(path)
    assert repaired["status"] == "failed"
    assert repaired["exit_code"] == 17
    assert repaired["in_progress"] == repaired["deferred"] == 0
    assert repaired["active_workers"] == []
    assert repaired["request_limiter"]["active_requests"] == 0

    assert mark_process_exit(path, exit_code=17) is True


def test_request_limiter_status_drops_stale_out_of_order_snapshots(
    tmp_path: Path,
) -> None:
    path = tmp_path / "status" / "locomo--gpt-oss.json"
    store = TaskStatusStore(
        path,
        run_id="run-1",
        task_id="locomo--gpt-oss",
        benchmark="locomo",
        provider="openai",
        model="gpt-oss",
    )

    # A newer snapshot (sequence 2, request completed) is written first, then
    # an older in-flight snapshot (sequence 1) arrives late from a different
    # thread. The stale write must not clobber the newer state.
    store.request_limiter_status(
        sequence=2,
        current_limit=6,
        max_limit=16,
        active_requests=0,
        active_context_tokens=0,
        context_token_budget=45875,
    )
    store.request_limiter_status(
        sequence=1,
        current_limit=6,
        max_limit=16,
        active_requests=1,
        active_context_tokens=5000,
        context_token_budget=45875,
    )

    state = read_status(path)
    assert state["request_limiter"]["active_requests"] == 0
    assert state["request_limiter"]["active_context_tokens"] == 0


def test_structured_output_uses_exact_lifecycle_events_and_completion_guard(
    tmp_path: Path,
) -> None:
    path = tmp_path / "task.json"
    store = TaskStatusStore(
        path,
        run_id="run-1",
        task_id="locomo--gemma",
        benchmark="locomo",
        provider="openai",
        model="gemma",
    )
    output = StructuredIngestionOutput(store)
    output.run_started(source="locomo", total_cases=2, workers=1)
    output.case_started(case_id="case-1")
    output.case_started(case_id="case-1")
    output.worker_status(
        0,
        lambda: "[1/2] case-1 · S1/1 T1/3 · P1/4 User LIVE · A1/3 · V0/2 · 00:07",
    )
    assert read_status(path)["active_workers"] == [
        {
            "worker_id": 0,
            "detail": (
                "[1/2] case-1 · S1/1 T1/3 · P1/4 User LIVE · "
                "A1/3 · V0/2 · 00:07"
            ),
        }
    ]
    output.worker_status(0, lambda: "Idle")
    output.case_failed(case_id="case-1", error=RuntimeError("retryable"))

    interim = read_status(path)
    assert interim["selected"] == 2
    assert interim["started"] == 1
    assert interim["in_progress"] == 0
    assert interim["failed"] == interim["finished"] == 0

    output.case_settled(case_id="case-1", succeeded=False)
    output.case_started(case_id="case-2")
    output.case_completed(
        completed=2,
        total=2,
        case_id="case-2",
        turns=1,
        display_metrics={"tags": 1},
    )
    assert read_status(path)["succeeded"] == 0
    output.case_settled(case_id="case-2", succeeded=True)
    summary = CaseRunSummary(
        total_cases=2,
        succeeded_cases=1,
        failed_cases=1,
        skipped_interactions=0,
        processed_interactions=1,
        failed_case_ids=("case-1",),
    )
    output.run_completed(summary)
    output.run_completed(summary)

    with pytest.raises(RuntimeError, match="Published summary differs"):
        output.run_completed(
            CaseRunSummary(
                total_cases=2,
                succeeded_cases=2,
                failed_cases=0,
                skipped_interactions=0,
                processed_interactions=2,
            )
        )
    output.close()

    final = read_status(path)
    assert final["status"] == "failed"
    assert final["succeeded"] == 1
    assert final["failed"] == 1


def test_structured_output_reports_cases_that_need_intervention(
    tmp_path: Path,
) -> None:
    path = tmp_path / "task.json"
    store = TaskStatusStore(
        path,
        run_id="run-1",
        task_id="longmemeval_s_cleaned--gemma",
        benchmark="longmemeval_s_cleaned",
        provider="openai",
        model="gemma",
    )
    output = StructuredIngestionOutput(store)
    output.run_started(
        source="longmemeval_s_cleaned",
        total_cases=1,
        workers=1,
    )
    output.case_started(case_id="case-1")
    error = CaseNeedsInterventionError(
        case_id="case-1",
        no_progress_attempts=8,
        progress_marker="completed_turns=12",
        blocked_identity="turn=t13;stage=mapping",
        last_error=RuntimeError("invalid model output"),
    )
    output.case_failed(case_id="case-1", error=error)
    output.case_settled(case_id="case-1", succeeded=False)
    output.close()

    state = read_status(path)
    assert state["failed"] == 1
    assert state["needs_intervention"] == 1
    assert state["needs_intervention_case_ids"] == ["case-1"]


def test_runtime_reporter_deduplicates_case_start_across_retries(
    tmp_path: Path,
) -> None:
    path = tmp_path / "task.json"
    store = TaskStatusStore(
        path,
        run_id="run-1",
        task_id="locomo--gemma",
        benchmark="locomo",
        provider="openai",
        model="gemma",
    )
    output = StructuredIngestionOutput(store)
    output.run_started(source="locomo", total_cases=1, workers=1)
    case = BenchmarkCase(
        benchmark="locomo",
        case_id="case-1",
        display_name="case-1",
        interactions=(),
    )
    from tests.ingestion_helpers import normalize_benchmark_case
    ingestion_case = normalize_benchmark_case(case)
    reporter = StandardIngestionProgressReporter(
        case_idx=1,
        total_cases=1,
        worker_id=0,
        log_fn=lambda _message: None,
        output=output,
        case=ingestion_case,
    )

    reporter.case_started(ingestion_case)
    reporter.case_started(ingestion_case)

    state = read_status(path)
    assert state["selected"] == 1
    assert state["started"] == 1
    output.close()


def test_resumed_successes_are_selected_but_not_started_in_this_launch(
    tmp_path: Path,
) -> None:
    path = tmp_path / "task.json"
    store = TaskStatusStore(
        path,
        run_id="run-1",
        task_id="locomo--gemma",
        benchmark="locomo",
        provider="openai",
        model="gemma",
    )
    output = StructuredIngestionOutput(store)
    output.run_started(source="locomo", total_cases=2, workers=1)
    output.run_completed(
        CaseRunSummary(
            total_cases=2,
            succeeded_cases=2,
            failed_cases=0,
            skipped_interactions=2,
            processed_interactions=0,
        )
    )
    output.close()

    state = read_status(path)
    assert state["selected"] == 2
    assert state["started"] == 0
    assert state["succeeded"] == state["finished"] == 2


def test_dashboard_reads_structured_status_files(tmp_path: Path) -> None:
    path = tmp_path / "task.json"
    store = TaskStatusStore(
        path,
        run_id="run-1",
        task_id="locomo--qwen3-small",
        benchmark="locomo",
        provider="openai",
        model="qwen3-small",
    )
    store.run_started(total=10)
    store.worker_status(
        0,
        active=True,
        detail="[7/10] locomo-7 · S2/3 T4/9 · P3/4 Map LIVE · A2/3 · V1/2 · 12:34",
    )
    store.request_limiter_status(
        sequence=1,
        current_limit=8,
        max_limit=8,
        active_requests=3,
        active_context_tokens=32000,
        context_token_budget=91750,
    )
    store.deferred_queue_updated(23)
    store.case_settled(case_id="case-1", succeeded=False)
    store.case_needs_intervention(case_id="case-1")

    dashboard = render_dashboard(
        run_id="run-1",
        started_at="2026-08-23T10:00:00Z",
        status_files=[path, tmp_path / "locomo--gemma.json"],
        dataset_repo="owner/dataset",
        current_benchmark="locomo",
        benchmark_position=1,
        benchmark_count=1,
        benchmark_status="running",
        allocated_provider_workers=0,
        busy_case_workers=0,
        active_provider_requests=0,
        provider_worker_cap=None,
        benchmark_results=[],
    )

    assert "locomo--qwen3-small" in dashboard
    assert "owner/dataset" in dashboard
    assert "running" in dashboard
    assert " 1 " in dashboard
    assert "locomo--gemma" in dashboard
    assert "pending" in dashboard
    assert "Active case details:" in dashboard
    assert "[7/10] locomo-7 · S2/3 T4/9 · P3/4 Map LIVE" in dashboard
    assert "Request limiter details:" in dashboard
    assert "8/8" in dashboard
    assert "32000/91750" in dashboard
    assert "needs intervention: 1 case(s) (case-1)" in dashboard

    lines = dashboard.splitlines()
    header = next(line for line in lines if line.startswith("TASK "))
    task_row = next(line for line in lines if line.startswith("locomo--qwen3-small"))
    assert task_row.index("23") == header.index("DEFERRED")


def test_run_id_includes_timestamp_and_operational_identity() -> None:
    value = make_run_id(
        now=datetime(2026, 8, 23, 10, 11, 12, tzinfo=timezone.utc),
        pod_name="pod/name",
    )

    assert value == "20260823T101112Z-pod-name"


def test_scheduler_serializes_benchmarks_for_one_model_and_honors_worker_cap(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def add_benchmark(payload) -> None:
        payload["benchmark_catalog"]["locomo-second"] = {
            "source": {
                "type": "git",
                "repository": "https://example.test/locomo-second.git",
                "revision": "a" * 40,
                "checkout_path": "benchmark/locomo-second",
            },
            "dataset": "data/locomo10.json",
            "output_name": "locomo/second/tag_graph",
        }
        payload["selection"]["benchmarks"].append(
            {"name": "locomo-second", "limit": 10}
        )

    config = load_run_config(_mutated_config(tmp_path, add_benchmark))
    monkeypatch.setenv("INGESTION_RUNS_ROOT", str(tmp_path / "runs"))
    supervisor = MatrixSupervisor(config, config_path=DEFAULT_CONFIG)
    first_gpt = next(task for task in config.tasks if task.task_id == "locomo--gpt-oss")
    second_gpt = next(
        task for task in config.tasks if task.task_id == "locomo-second--gpt-oss"
    )
    gemma = next(task for task in config.tasks if task.task_id == "locomo--gemma")
    supervisor.active[first_gpt.task_id] = SimpleNamespace(task=first_gpt)

    assert supervisor._can_launch(second_gpt) is False
    assert supervisor._can_launch(gemma) is True


def test_deployment_uses_the_new_bootstrap_and_config_boundary() -> None:
    deployment = (DEPLOY_ROOT / "deployment.yaml").read_text(encoding="utf-8")
    entrypoint = (DEPLOY_ROOT / "entrypoint.sh").read_text(encoding="utf-8")

    assert "exec bash deploy/nautilus/ingestion/entrypoint.sh" in deployment
    assert "RUN_CONFIG_PATH" in deployment
    assert "run-config-longmemeval-role-aware.yaml" in deployment
    role_aware_config = load_run_config(LONGMEMEVAL_ROLE_AWARE_CONFIG)
    assert role_aware_config.output_relative_base == "role_aware_messages_v3"
    assert "four-pass-v6-role-aware-v3" in deployment
    assert "four-pass-v6-role-aware-v3-artifacts" in deployment
    assert {task.model for task in role_aware_config.tasks} == {
        "gpt-oss",
        "gemma",
        "qwen3-small",
    }
    assert {
        task.benchmark for task in role_aware_config.tasks
    } == {"longmemeval_s_cleaned"}
    assert "memory: 12Gi" in deployment
    assert "memory: 14Gi" in deployment
    assert "multi-model-runner.sh" not in deployment
    assert "runner-script.sh" not in deployment
    assert "LOCOMO_REPOSITORY" not in deployment
    assert "LOCOMO_REVISION" not in deployment
    assert "prepare_benchmarks.py" in entrypoint
    assert "exec python deploy/nautilus/ingestion/run_matrix.py" in entrypoint
    assert "OPENAI_API_KEY" not in DEFAULT_CONFIG.read_text(encoding="utf-8")


def test_relation_hierarchy_pilot_uses_explicit_cases_and_spare_keys() -> None:
    pilot_path = DEPLOY_ROOT / "run-config-relation-hierarchy-pilot.yaml"
    config = load_run_config(pilot_path)

    assert len(config.tasks) == 1
    task = config.tasks[0]
    assert task.model == "qwen3-small"
    assert task.api_key_slots == (7, 8)
    assert task.limit == 16
    assert len(task.case_ids) == 16
    assert len(set(task.case_ids)) == 16
    assert config.selected_benchmarks[0].case_ids == task.case_ids


def test_paper_relation_hierarchy_matrix_order_and_scope() -> None:
    config = load_run_config(
        DEPLOY_ROOT / "run-config-paper-relation-hierarchy.yaml"
    )

    assert [benchmark.name for benchmark in config.selected_benchmarks] == [
        "longmemeval_oracle",
        "locomo",
        "atant",
        "longmemeval_s_cleaned",
    ]
    assert [benchmark.limit for benchmark in config.selected_benchmarks] == [
        500,
        10,
        250,
        500,
    ]
    assert tuple(
        task.model
        for task in config.tasks
        if task.benchmark == "longmemeval_oracle"
    ) == ("gpt-oss", "gemma", "qwen3-small")
    assert config.benchmark_execution == "per_model_sequential"
    assert config.max_parallel_runs == 3
    assert len(config.tasks) == 12


def test_paper_relation_hierarchy_s_cleaned_resume_scope() -> None:
    config = load_run_config(
        DEPLOY_ROOT
        / "run-config-paper-relation-hierarchy-s-cleaned.yaml"
    )

    assert [benchmark.name for benchmark in config.selected_benchmarks] == [
        "longmemeval_s_cleaned",
    ]
    assert [benchmark.limit for benchmark in config.selected_benchmarks] == [
        500,
    ]
    assert tuple(task.model for task in config.tasks) == (
        "gpt-oss",
        "gemma",
        "qwen3-small",
    )
    assert config.output_relative_base == "relation_hierarchy_v1"


def test_paper_relation_hierarchy_deployment_projects_to_flat_main() -> None:
    deployment = (
        DEPLOY_ROOT / "deployment-paper-relation-hierarchy.yaml"
    ).read_text(encoding="utf-8")

    assert 'name: DATA_REPO_BRANCH\n              value: "main"' in deployment
    assert (
        'name: DATA_REPO_ARTIFACTS_BRANCH\n              value: "artifacts"'
        in deployment
    )
    assert (
        'name: DATA_REPO_PRIMARY_PREFIX\n'
        '              value: "relation_hierarchy_v1"'
        in deployment
    )
    assert "claimName: ysc-storage-claim" in deployment
    assert 'value: "four-pass-v6-paper-relation-hierarchy-v1"' not in deployment
    assert (
        'value: "four-pass-v6-paper-relation-hierarchy-v1-artifacts"'
        not in deployment
    )


def _initialize_benchmark_source(tmp_path: Path, *, with_dataset: bool = True):
    source = tmp_path / "source"
    subprocess.run(
        ["git", "init", "--initial-branch=main", str(source)],
        check=True,
        capture_output=True,
        text=True,
    )
    subprocess.run(
        ["git", "config", "user.name", "test"],
        cwd=source,
        check=True,
    )
    subprocess.run(
        ["git", "config", "user.email", "test@example.com"],
        cwd=source,
        check=True,
    )
    if with_dataset:
        dataset = source / "data" / "dataset.json"
        dataset.parent.mkdir(parents=True)
        dataset.write_text("[]\n", encoding="utf-8")
    else:
        (source / "README.md").write_text("benchmark\n", encoding="utf-8")
    subprocess.run(["git", "add", "."], cwd=source, check=True)
    subprocess.run(
        ["git", "commit", "-m", "fixture"],
        cwd=source,
        check=True,
        capture_output=True,
        text=True,
    )
    revision = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=source,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    return source, revision


def _benchmark_preparation_config(
    tmp_path: Path,
    *,
    source: Path,
    revision: str,
) -> Path:
    def mutate(payload) -> None:
        payload["selection"]["models"] = ["gpt-oss"]
        payload["benchmark_catalog"]["locomo"] = {
            "source": {
                "type": "git",
                "repository": str(source),
                "revision": revision,
                "checkout_path": "benchmark/locomo",
            },
            "dataset": "data/dataset.json",
            "output_name": "locomo/tag_graph",
        }

    return _mutated_config(tmp_path, mutate)


def test_benchmark_preparation_fetches_only_selected_catalog_entries(
    tmp_path: Path,
) -> None:
    source, revision = _initialize_benchmark_source(tmp_path)
    config_path = _benchmark_preparation_config(
        tmp_path,
        source=source,
        revision=revision,
    )
    config = load_run_config(config_path)
    checkout_root = tmp_path / "checkout-root"

    prepare_selected_benchmarks(config, repository_root=checkout_root)
    prepare_selected_benchmarks(config, repository_root=checkout_root)

    checkout = checkout_root / "benchmark" / "locomo"
    assert (checkout / "data" / "dataset.json").is_file()
    assert subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=checkout,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip() == revision
    assert not (checkout_root / "benchmark" / "longmemeval").exists()


def test_benchmark_preparation_downloads_one_pinned_huggingface_file(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    revision = "9" * 40

    def mutate(payload) -> None:
        payload["selection"]["benchmarks"] = [
            {"name": "longmemeval_s_cleaned", "limit": 500}
        ]
        payload["selection"]["models"] = ["gpt-oss"]
        payload["benchmark_catalog"] = {
            "longmemeval_s_cleaned": {
                "adapter": "longmemeval",
                "source": {
                    "type": "huggingface",
                    "repository": "owner/dataset",
                    "revision": revision,
                    "checkout_path": "benchmark/longmemeval_s_cleaned",
                },
                "dataset": "longmemeval_s_cleaned.json",
                "output_name": "longmemeval/longmemeval_s_cleaned/tag_graph",
            }
        }

    config = load_run_config(_mutated_config(tmp_path, mutate))
    calls = []

    def fake_download(**kwargs) -> Path:
        calls.append(kwargs)
        target = kwargs["checkout"] / kwargs["filename"]
        target.write_text("[]\n", encoding="utf-8")
        return target

    monkeypatch.setattr(
        preparation_module,
        "_download_huggingface_dataset",
        fake_download,
    )
    checkout_root = tmp_path / "checkout-root"

    prepare_selected_benchmarks(config, repository_root=checkout_root)

    assert calls == [
        {
            "repository": "owner/dataset",
            "revision": revision,
            "filename": "longmemeval_s_cleaned.json",
            "checkout": checkout_root / "benchmark/longmemeval_s_cleaned",
        }
    ]
    task = config.tasks[0]
    assert task.benchmark == "longmemeval_s_cleaned"
    assert task.ingestion_benchmark == "longmemeval"
    assert task.output_relative_root == (
        "longmemeval/longmemeval_s_cleaned/tag_graph/openai/gpt-oss"
    )


def test_benchmark_preparation_rejects_origin_mismatch_and_missing_dataset(
    tmp_path: Path,
) -> None:
    source, revision = _initialize_benchmark_source(tmp_path)
    config = load_run_config(
        _benchmark_preparation_config(
            tmp_path,
            source=source,
            revision=revision,
        )
    )
    checkout_root = tmp_path / "checkout-root"
    prepare_selected_benchmarks(config, repository_root=checkout_root)

    other_source, other_revision = _initialize_benchmark_source(
        tmp_path / "other"
    )
    mismatched = load_run_config(
        _benchmark_preparation_config(
            tmp_path / "mismatch",
            source=other_source,
            revision=other_revision,
        )
    )
    with pytest.raises(BenchmarkPreparationError, match="unexpected origin"):
        prepare_selected_benchmarks(mismatched, repository_root=checkout_root)

    missing_source, missing_revision = _initialize_benchmark_source(
        tmp_path / "missing",
        with_dataset=False,
    )
    missing = load_run_config(
        _benchmark_preparation_config(
            tmp_path / "missing-config",
            source=missing_source,
            revision=missing_revision,
        )
    )
    with pytest.raises(BenchmarkPreparationError, match="dataset does not exist"):
        prepare_selected_benchmarks(
            missing,
            repository_root=tmp_path / "missing-checkout-root",
        )
