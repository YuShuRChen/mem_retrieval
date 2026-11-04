"""Tests for portable ingestion matrix scheduling phases."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest
import yaml

from deploy.ingestion import run_matrix as matrix_module
from deploy.ingestion.prepare_benchmarks import (
    BenchmarkPreparationError,
    prepare_selected_benchmarks,
)
from deploy.ingestion.progress_state import TaskStatusStore, read_status
from deploy.ingestion.run_matrix import (
    MatrixSupervisor,
    RunConfigError,
    load_run_config,
    render_dashboard,
    write_resolved_config,
)


REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
DEPLOY_ROOT = REPOSITORY_ROOT / "deploy" / "ingestion"
DEFAULT_CONFIG = DEPLOY_ROOT / "run-config.yaml"


def _write_policy_config(
    tmp_path: Path,
    *,
    cap: object = None,
    max_parallel_runs: int = 1,
    continue_after_failure: bool = True,
    benchmark_count: int = 1,
    workers_per_key: int = 1,
    selected_models: list[str] | None = None,
    mutate=None,
) -> Path:
    payload = yaml.safe_load(DEFAULT_CONFIG.read_text(encoding="utf-8"))
    payload["run"].update(
        {
            "max_parallel_runs": max_parallel_runs,
            "max_total_provider_workers": cap,
            "benchmark_execution": "per_model_sequential",
            "continue_after_benchmark_failure": continue_after_failure,
        }
    )
    for model in payload["model_catalog"].values():
        model["workers_per_key"] = workers_per_key
        capacity = len(model["api_key_slots"]) * workers_per_key
        model["request_limiter"]["initial_limit"] = min(
            model["request_limiter"]["initial_limit"], capacity
        )
        model["request_limiter"]["max_limit"] = min(
            model["request_limiter"]["max_limit"], capacity
        )
    if selected_models is not None:
        payload["selection"]["models"] = selected_models
    if benchmark_count == 2:
        payload["benchmark_catalog"]["second"] = {
            "source": {
                "type": "git",
                "repository": "https://example.test/second.git",
                "revision": "b" * 40,
                "checkout_path": "benchmark/second",
            },
            "dataset": "data/second.json",
            "output_name": "second/tag_graph",
        }
        payload["selection"]["benchmarks"].append(
            {"name": "second", "limit": 20}
        )
    if mutate is not None:
        mutate(payload)
    path = tmp_path / "run-config.yaml"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    return path


def test_checked_in_config_disables_cap_and_enables_per_model_continuation() -> None:
    payload = yaml.safe_load(DEFAULT_CONFIG.read_text(encoding="utf-8"))

    assert payload["run"]["max_total_provider_workers"] is None
    assert payload["run"]["benchmark_execution"] == "per_model_sequential"
    assert payload["run"]["continue_after_benchmark_failure"] is True


@pytest.mark.parametrize("cap", [0, -1, True, False, "8", 8.0, [], {}])
def test_provider_worker_cap_rejects_invalid_values(
    tmp_path: Path,
    cap: object,
) -> None:
    with pytest.raises(RunConfigError, match="max_total_provider_workers"):
        load_run_config(_write_policy_config(tmp_path, cap=cap))


@pytest.mark.parametrize("value", ["parallel", None, True, 1])
def test_benchmark_execution_requires_exact_per_model_sequential_policy(
    tmp_path: Path,
    value: object,
) -> None:
    path = _write_policy_config(
        tmp_path,
        mutate=lambda payload: payload["run"].update(
            benchmark_execution=value
        ),
    )

    with pytest.raises(RunConfigError, match="must be exactly per_model_sequential"):
        load_run_config(path)


@pytest.mark.parametrize("value", ["true", 1, None])
def test_continue_after_benchmark_failure_requires_boolean(
    tmp_path: Path,
    value: object,
) -> None:
    path = _write_policy_config(
        tmp_path,
        mutate=lambda payload: payload["run"].update(
            continue_after_benchmark_failure=value
        ),
    )

    with pytest.raises(RunConfigError, match="must be a boolean"):
        load_run_config(path)


@pytest.mark.parametrize("cap", [None, 6, 8])
def test_provider_worker_cap_accepts_null_or_positive_integer(
    tmp_path: Path,
    cap: int | None,
) -> None:
    config = load_run_config(_write_policy_config(tmp_path, cap=cap))

    assert config.max_total_provider_workers == cap


def test_inactive_oversized_model_is_not_constrained_by_run_cap(
    tmp_path: Path,
) -> None:
    def add_inactive(payload) -> None:
        payload["provider_catalog"]["alternate"] = {
            "api_key_slots": list(range(20, 40)),
        }
        payload["model_catalog"]["inactive-huge"] = {
            "provider": "alternate",
            "api_key_slots": [20],
            "workers_per_key": 100,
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

    config = load_run_config(
        _write_policy_config(tmp_path, cap=6, mutate=add_inactive)
    )

    assert "inactive-huge" not in {task.model for task in config.tasks}


def test_selected_model_larger_than_enabled_cap_is_rejected(
    tmp_path: Path,
) -> None:
    with pytest.raises(RunConfigError, match="above the global limit"):
        load_run_config(
            _write_policy_config(
                tmp_path,
                cap=3,
                workers_per_key=2,
                selected_models=["gpt-oss"],
            )
        )


def test_selected_model_larger_than_disabled_cap_is_accepted(
    tmp_path: Path,
) -> None:
    config = load_run_config(
        _write_policy_config(
            tmp_path,
            cap=None,
            workers_per_key=10,
            selected_models=["gpt-oss"],
        )
    )

    assert config.tasks[0].provider_workers == 20


def test_selected_models_may_share_authentication_key_slots(
    tmp_path: Path,
) -> None:
    def add_overlap(payload) -> None:
        payload["model_catalog"]["inactive-overlap"] = {
            "provider": "openai",
            "api_key_slots": [1, 2],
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

    inactive_path = _write_policy_config(tmp_path / "inactive", mutate=add_overlap)
    load_run_config(inactive_path)

    def select_overlap(payload) -> None:
        add_overlap(payload)
        payload["selection"]["models"] = ["gpt-oss", "inactive-overlap"]

    selected_path = _write_policy_config(tmp_path / "selected", mutate=select_overlap)
    config = load_run_config(selected_path)
    assert [task.api_key_slots for task in config.tasks] == [
        (1, 2),
        (1, 2),
    ]


def test_resolved_config_records_nullable_cap_and_benchmark_policies(
    tmp_path: Path,
) -> None:
    config = load_run_config(
        _write_policy_config(
            tmp_path,
            cap=None,
            continue_after_failure=False,
            benchmark_count=2,
        )
    )
    path = tmp_path / "resolved-config.json"

    write_resolved_config(
        path,
        config=config,
        run_id="run-1",
        data_repo_root=tmp_path / "data",
    )

    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["run"]["max_total_provider_workers"] is None
    assert payload["run"]["benchmark_execution"] == "per_model_sequential"
    assert payload["run"]["continue_after_benchmark_failure"] is False
    assert [item["name"] for item in payload["selected_benchmarks"]] == [
        "locomo",
        "second",
    ]
    assert payload["selected_benchmarks"][0]["source"]["revision"] == (
        "3eb6f2c585f5e1699204e3c3bdf7adc5c28cb376"
    )


def test_validation_reports_uncapped_peak_without_multiplying_benchmarks(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    path = _write_policy_config(
        tmp_path,
        cap=None,
        benchmark_count=2,
        workers_per_key=2,
        max_parallel_runs=3,
    )

    assert matrix_module.main(["--config", str(path), "--validate-only"]) == 0
    output = capsys.readouterr().out
    assert "Selected tasks: 3 models per benchmark, 2 benchmarks" in output
    assert "Estimated peak provider workers: 12" in output
    assert "Global provider-worker cap: disabled" in output
    assert "Benchmark execution: per_model_sequential" in output


def test_validation_reports_enabled_cap_and_uncapped_peak(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    path = _write_policy_config(
        tmp_path,
        cap=12,
        benchmark_count=2,
        workers_per_key=2,
        max_parallel_runs=3,
    )

    assert matrix_module.main(["--config", str(path), "--validate-only"]) == 0
    output = capsys.readouterr().out
    assert "Estimated uncapped peak provider workers: 12" in output
    assert "Global provider-worker cap: 12" in output


class _ControlledProcess:
    _next_pid = 41000

    def __init__(self) -> None:
        self.pid = self.__class__._next_pid
        self.__class__._next_pid += 1
        self.return_code: int | None = None

    def poll(self) -> int | None:
        return self.return_code


def _controlled_supervisor(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    cap: int | None = None,
    max_parallel_runs: int = 1,
    continue_after_failure: bool = True,
) -> tuple[MatrixSupervisor, list[str]]:
    config_path = _write_policy_config(
        tmp_path,
        cap=cap,
        max_parallel_runs=max_parallel_runs,
        continue_after_failure=continue_after_failure,
        benchmark_count=2,
    )
    config = load_run_config(config_path)
    monkeypatch.setenv("INGESTION_RUNS_ROOT", str(tmp_path / "runs"))
    monkeypatch.setenv("DATA_REPO_ROOT", str(tmp_path / "data-repo"))
    supervisor = MatrixSupervisor(config, config_path=config_path)
    launched: list[str] = []

    def fake_popen(command, **_kwargs):
        assert command[:3] == [
            matrix_module.sys.executable,
            "-m",
            "deploy.ingestion.run_ingestion",
        ]
        task_id = command[command.index("--task-id") + 1]
        launched.append(task_id)
        return _ControlledProcess()

    monkeypatch.setattr(matrix_module.subprocess, "Popen", fake_popen)
    return supervisor, launched


def _settle_active_task(
    supervisor: MatrixSupervisor,
    task_id: str,
    *,
    exit_code: int,
) -> None:
    record = supervisor.active[task_id]
    store = TaskStatusStore(
        record.status_file,
        run_id=supervisor.run_id,
        task_id=task_id,
        benchmark=record.task.benchmark,
        provider=record.task.provider,
        model=record.task.model,
    )
    store.finish(
        status="succeeded" if exit_code == 0 else "failed",
        exit_code=exit_code,
        total=0,
        succeeded=0,
        failed=0,
    )
    record.process.return_code = exit_code
    supervisor._collect_finished()


def test_each_model_advances_without_a_cross_model_benchmark_barrier(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    supervisor, launched = _controlled_supervisor(tmp_path, monkeypatch)

    supervisor._launch_available()
    assert launched == ["locomo--gpt-oss"]

    _settle_active_task(supervisor, "locomo--gpt-oss", exit_code=0)
    supervisor._launch_available()
    assert launched == ["locomo--gpt-oss", "second--gpt-oss"]
    assert "locomo--gpt-oss" not in supervisor.active
    assert "second--gpt-oss" in supervisor.active

    _settle_active_task(supervisor, "second--gpt-oss", exit_code=0)
    supervisor._launch_available()
    assert launched == [
        "locomo--gpt-oss",
        "second--gpt-oss",
        "locomo--gemma",
    ]


def test_structured_supervisor_status_tracks_benchmark_phase_transition(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    supervisor, _ = _controlled_supervisor(tmp_path, monkeypatch)

    supervisor._launch_available()
    first = read_status(supervisor.supervisor_status_path)
    assert first["current_benchmark"] == "locomo"
    assert first["benchmark_position"] == 1
    assert first["benchmark_count"] == 2
    assert first["benchmark_status"] == "running"
    assert first["schema_version"] == 1
    assert first["active_provider_workers"] == 2
    assert first["allocated_provider_workers"] == 2
    assert first["busy_provider_workers"] == 0
    assert first["busy_case_workers"] == 0
    assert first["active_provider_requests"] == 0
    assert first["provider_worker_cap"] is None

    record = supervisor.active["locomo--gpt-oss"]
    store = TaskStatusStore(
        record.status_file,
        run_id=supervisor.run_id,
        task_id=record.task.task_id,
        benchmark=record.task.benchmark,
        provider=record.task.provider,
        model=record.task.model,
    )
    store.run_started(total=10)
    store.worker_status(0, active=True)
    store.request_limiter_status(
        sequence=1,
        current_limit=1,
        max_limit=2,
        active_requests=1,
        active_context_tokens=100,
        context_token_budget=1000,
    )
    supervisor._write_supervisor_status()
    updated = read_status(supervisor.supervisor_status_path)
    assert updated["busy_provider_workers"] == 1
    assert updated["busy_case_workers"] == 1
    assert updated["active_provider_requests"] == 1

    _settle_active_task(supervisor, "locomo--gpt-oss", exit_code=0)
    supervisor._launch_available()

    second = read_status(supervisor.supervisor_status_path)
    # Other models remain on locomo, while GPT-OSS is already on second.
    assert second["current_benchmark"] == "locomo"
    assert second["benchmark_position"] == 1
    assert second["benchmark_count"] == 2
    assert second["benchmark_status"] == "running"


def test_models_share_a_provider_but_launch_concurrently_when_allowed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    supervisor, launched = _controlled_supervisor(
        tmp_path,
        monkeypatch,
        cap=None,
        max_parallel_runs=3,
    )

    supervisor._launch_available()

    assert launched == [
        "locomo--gpt-oss",
        "locomo--gemma",
        "locomo--qwen3-small",
    ]


def test_launch_failure_is_not_retried_from_a_stale_pending_snapshot(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    supervisor, _ = _controlled_supervisor(tmp_path, monkeypatch)
    attempts: list[str] = []

    def fake_popen(command, **_kwargs):
        task_id = command[command.index("--task-id") + 1]
        attempts.append(task_id)
        if task_id == "locomo--gpt-oss":
            raise OSError("simulated process creation failure")
        return _ControlledProcess()

    monkeypatch.setattr(matrix_module.subprocess, "Popen", fake_popen)

    supervisor._launch_available()

    assert attempts == ["locomo--gpt-oss", "locomo--gemma"]
    assert read_status(
        supervisor.status_dir / "locomo--gpt-oss.json"
    )["status"] == "failed"
    assert read_status(
        supervisor.status_dir / "second--gpt-oss.json"
    )["status"] == "not_run"


def test_mixed_failed_and_skipped_benchmark_is_completed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    supervisor, _ = _controlled_supervisor(tmp_path, monkeypatch)
    supervisor.status_dir.mkdir(parents=True)
    for task in supervisor.config.tasks:
        if task.benchmark != "locomo":
            continue
        TaskStatusStore(
            supervisor._status_file(task),
            run_id=supervisor.run_id,
            task_id=task.task_id,
            benchmark=task.benchmark,
            provider=task.provider,
            model=task.model,
        ).finish(
            status="failed" if task.model == "gpt-oss" else "not_run",
            exit_code=1 if task.model == "gpt-oss" else None,
            error="simulated failure",
        )

    locomo = supervisor._benchmark_results()[0]

    assert locomo["status"] == "completed"
    assert locomo["failed"] == 1


def test_future_benchmark_with_only_a_failed_models_skip_is_pending(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    supervisor, _ = _controlled_supervisor(tmp_path, monkeypatch)
    supervisor.status_dir.mkdir(parents=True)
    skipped = next(
        task
        for task in supervisor.config.tasks
        if task.benchmark == "second" and task.model == "gpt-oss"
    )
    TaskStatusStore(
        supervisor._status_file(skipped),
        run_id=supervisor.run_id,
        task_id=skipped.task_id,
        benchmark=skipped.benchmark,
        provider=skipped.provider,
        model=skipped.model,
    ).finish(
        status="not_run",
        exit_code=None,
        error="simulated earlier model failure",
    )

    second = supervisor._benchmark_results()[1]

    assert second["status"] == "pending"


def test_completed_model_starts_its_next_benchmark_while_peers_continue(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    supervisor, launched = _controlled_supervisor(
        tmp_path,
        monkeypatch,
        cap=None,
        max_parallel_runs=3,
    )

    supervisor._launch_available()
    assert launched == [
        "locomo--gpt-oss",
        "locomo--gemma",
        "locomo--qwen3-small",
    ]

    _settle_active_task(supervisor, "locomo--gpt-oss", exit_code=0)
    supervisor._launch_available()
    assert launched == [
        "locomo--gpt-oss",
        "locomo--gemma",
        "locomo--qwen3-small",
        "second--gpt-oss",
    ]
    assert "locomo--gemma" in supervisor.active
    assert "locomo--qwen3-small" in supervisor.active


def _run_with_immediate_processes(
    supervisor: MatrixSupervisor,
    monkeypatch: pytest.MonkeyPatch,
    exit_codes: dict[str, int],
) -> tuple[int, list[str]]:
    launched: list[str] = []
    tasks = {task.task_id: task for task in supervisor.config.tasks}

    class ImmediateProcess:
        _next_pid = 51000

        def __init__(self, return_code: int) -> None:
            self.pid = self.__class__._next_pid
            self.__class__._next_pid += 1
            self.return_code = return_code

        def poll(self) -> int:
            return self.return_code

    def fake_popen(command, **_kwargs):
        task_id = command[command.index("--task-id") + 1]
        status_path = Path(command[command.index("--status-file") + 1])
        launched.append(task_id)
        task = tasks[task_id]
        code = exit_codes.get(task_id, 0)
        store = TaskStatusStore(
            status_path,
            run_id=supervisor.run_id,
            task_id=task_id,
            benchmark=task.benchmark,
            provider=task.provider,
            model=task.model,
        )
        store.finish(
            status="succeeded" if code == 0 else "failed",
            exit_code=code,
            total=0,
            succeeded=0,
            failed=0,
        )
        if code == 0:
            output = supervisor.data_repo_root / task.output_relative_root / "result.txt"
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_text("preserved\n", encoding="utf-8")
        return ImmediateProcess(code)

    monkeypatch.setattr(matrix_module.subprocess, "Popen", fake_popen)
    monkeypatch.setattr(matrix_module.signal, "signal", lambda *_args: None)
    monkeypatch.setattr(matrix_module.time, "sleep", lambda _seconds: None)
    monkeypatch.setattr(supervisor, "_checkpoint", lambda _phase: True)
    monkeypatch.setattr(supervisor, "_send_email", lambda *_args, **_kwargs: True)
    return supervisor.run(), launched


def test_optional_email_is_skipped_when_smtp_is_not_configured(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    config_path = _write_policy_config(
        tmp_path,
        mutate=lambda payload: payload["run"].update(email_required=False),
    )
    config = load_run_config(config_path)
    monkeypatch.setenv("INGESTION_RUNS_ROOT", str(tmp_path / "runs"))
    monkeypatch.delenv("SMTP_HOST", raising=False)
    monkeypatch.delenv("EMAIL_TO", raising=False)
    supervisor = MatrixSupervisor(config, config_path=config_path)

    def unexpected_subprocess(*_args, **_kwargs):
        raise AssertionError("optional email should not start a subprocess")

    monkeypatch.setattr(matrix_module.subprocess, "run", unexpected_subprocess)

    assert supervisor._send_email("PROGRESS", exit_code=0) is True
    assert "skipping optional email" in capsys.readouterr().out


def test_failure_continuation_runs_later_benchmark_but_final_result_fails(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    supervisor, _ = _controlled_supervisor(
        tmp_path,
        monkeypatch,
        continue_after_failure=True,
    )

    exit_code, launched = _run_with_immediate_processes(
        supervisor,
        monkeypatch,
        {"locomo--gpt-oss": 2},
    )

    assert launched == [
        "locomo--gpt-oss",
        "locomo--gemma",
        "second--gemma",
        "locomo--qwen3-small",
        "second--qwen3-small",
    ]
    assert exit_code != 0


def test_failure_stop_finishes_siblings_and_marks_future_tasks_not_run(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    supervisor, _ = _controlled_supervisor(
        tmp_path,
        monkeypatch,
        continue_after_failure=False,
    )

    exit_code, launched = _run_with_immediate_processes(
        supervisor,
        monkeypatch,
        {"locomo--gpt-oss": 2},
    )

    assert launched == ["locomo--gpt-oss"]
    assert exit_code != 0
    for model in ("gemma", "qwen3-small"):
        state = read_status(supervisor.status_dir / f"locomo--{model}.json")
        assert state["status"] == "not_run"
        assert state["exit_code"] is None


def test_dashboard_reports_phase_concurrency_and_final_benchmark_summaries(
    tmp_path: Path,
) -> None:
    status_path = tmp_path / "status" / "locomo--gemma.json"
    store = TaskStatusStore(
        status_path,
        run_id="run-1",
        task_id="locomo--gemma",
        benchmark="locomo",
        provider="openai",
        model="gemma",
    )
    store.run_started(total=10)
    store.worker_status(
        0,
        active=True,
        detail="[4/10] locomo-4 · S1/2 T5/8 · P4/4 Prune LIVE · A1/3 · V0/2 · 08:09",
    )
    store.request_limiter_status(
        sequence=1,
        current_limit=8,
        max_limit=8,
        active_requests=1,
        active_context_tokens=16000,
        context_token_budget=91750,
    )
    (tmp_path / "historical.log").write_text(
        "succeeded=999 failed=999 in_progress=999\n",
        encoding="utf-8",
    )
    (tmp_path / "ingestion_manifest.json").write_text(
        '{"succeeded": 999, "failed": 999}\n',
        encoding="utf-8",
    )

    dashboard = render_dashboard(
        run_id="run-1",
        started_at="2026-08-23T10:00:00Z",
        status_files=[status_path, tmp_path / "status" / "second--gemma.json"],
        dataset_repo="owner/dataset",
        current_benchmark="locomo",
        benchmark_position=1,
        benchmark_count=2,
        benchmark_status="running",
        allocated_provider_workers=2,
        busy_case_workers=1,
        active_provider_requests=1,
        provider_worker_cap=None,
        benchmark_results=[
            {
                "benchmark": "locomo",
                "status": "completed",
                "succeeded": 3,
                "failed": 0,
            },
            {
                "benchmark": "second",
                "status": "completed",
                "succeeded": 2,
                "failed": 1,
            },
        ],
    )

    assert "Run ID: run-1" in dashboard
    assert "Started at: 2026-08-23T10:00:00Z" in dashboard
    assert "Current benchmark: locomo" in dashboard
    assert "Benchmark position: 1/2" in dashboard
    assert "Benchmark status: running" in dashboard
    assert "Allocated provider workers: 2" in dashboard
    assert "Busy case workers: 1" in dashboard
    assert "Active provider requests: 1" in dashboard
    assert "Global provider-worker cap: disabled" in dashboard
    assert "IN_PROGRESS" in dashboard
    assert "Active case details:" in dashboard
    assert "[4/10] locomo-4 · S1/2 T5/8 · P4/4 Prune LIVE" in dashboard
    assert "Request limiter details:" in dashboard
    assert "16000/91750" in dashboard
    assert "locomo: completed, 3 succeeded, 0 failed" in dashboard
    assert "second: completed, 2 succeeded, 1 failed" in dashboard
    assert "999" not in dashboard


def test_checkpoint_timeout_terminates_its_process_group(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    supervisor, _ = _controlled_supervisor(tmp_path, monkeypatch)
    signals: list[tuple[int, int]] = []

    class HangingCheckpoint:
        pid = 61234
        terminated = False

        def poll(self):
            return -15 if self.terminated else None

        def wait(self, *, timeout=None):
            if not self.terminated:
                raise subprocess.TimeoutExpired("checkpoint", timeout)
            return -15

    checkpoint = HangingCheckpoint()
    launched: list[tuple[list[str], dict]] = []

    def fake_popen(command, **kwargs):
        launched.append((command, kwargs))
        return checkpoint

    def fake_killpg(pid: int, signal_number: int) -> None:
        signals.append((pid, signal_number))
        checkpoint.terminated = True

    monkeypatch.setattr(matrix_module.subprocess, "Popen", fake_popen)
    monkeypatch.setattr(matrix_module.os, "killpg", fake_killpg)

    assert supervisor._checkpoint("periodic") is False
    assert launched[0][0][2:4] == ["checkpoint", "periodic"]
    assert launched[0][1]["start_new_session"] is True
    assert signals == [(checkpoint.pid, matrix_module.signal.SIGTERM)]
    assert supervisor._checkpoint_process is None


def test_periodic_checkpoint_is_nonblocking_and_does_not_overlap(tmp_path, monkeypatch):
    supervisor, _ = _controlled_supervisor(tmp_path, monkeypatch)
    launched = []

    class Checkpoint:
        pid = 61237
        returncode = None

        def poll(self):
            return self.returncode

        def wait(self, *, timeout=None):
            assert self.returncode is not None, "must not wait on live periodic upload"
            return self.returncode

    checkpoint = Checkpoint()
    monkeypatch.setattr(matrix_module.subprocess, "Popen", lambda *a, **k: launched.append(a) or checkpoint)
    assert supervisor._start_checkpoint("periodic")
    assert supervisor._start_checkpoint("periodic")
    supervisor._poll_checkpoint()
    assert len(launched) == 1
    assert supervisor._checkpoint_process is checkpoint
    checkpoint.returncode = 0
    supervisor._poll_checkpoint()
    assert supervisor._checkpoint_process is None
    assert not supervisor.periodic_checkpoint_failed
    assert supervisor._checkpoint_last_success_at is not None
    supervisor._write_supervisor_status()
    state = json.loads(supervisor.supervisor_status_path.read_text())
    assert state["checkpoint"]["status"] == "succeeded"
    assert state["checkpoint"]["last_success_at"] is not None


def test_periodic_checkpoint_failure_is_reported(tmp_path, monkeypatch):
    supervisor, _ = _controlled_supervisor(tmp_path, monkeypatch)

    class Checkpoint:
        pid = 61238

        def poll(self):
            return 1

        def wait(self, *, timeout=None):
            return 1

    monkeypatch.setattr(matrix_module.subprocess, "Popen", lambda *a, **k: Checkpoint())
    assert supervisor._start_checkpoint("periodic")
    supervisor._poll_checkpoint()
    assert supervisor.periodic_checkpoint_failed
    assert supervisor._checkpoint_process is None


def test_periodic_checkpoint_deadline_terminates_upload(tmp_path, monkeypatch):
    supervisor, _ = _controlled_supervisor(tmp_path, monkeypatch)
    signals = []

    class Checkpoint:
        pid = 61239
        terminated = False

        def poll(self):
            return -15 if self.terminated else None

        def wait(self, *, timeout=None):
            if not self.terminated:
                raise subprocess.TimeoutExpired("checkpoint", timeout)
            return -15

    checkpoint = Checkpoint()
    monkeypatch.setattr(matrix_module.subprocess, "Popen", lambda *a, **k: checkpoint)
    monkeypatch.setattr(matrix_module.os, "killpg", lambda pid, sig: signals.append((pid, sig)) or setattr(checkpoint, "terminated", True))
    monkeypatch.setattr(matrix_module.time, "monotonic", lambda: 0)
    assert supervisor._start_checkpoint("periodic")
    monkeypatch.setattr(matrix_module.time, "monotonic", lambda: matrix_module.CHECKPOINT_TIMEOUT_SECONDS)
    supervisor._poll_checkpoint()
    assert signals == [(checkpoint.pid, matrix_module.signal.SIGTERM)]
    assert supervisor.periodic_checkpoint_failed
    assert supervisor._checkpoint_process is None


def test_final_checkpoint_drains_periodic_before_starting_new_upload(tmp_path, monkeypatch):
    supervisor, _ = _controlled_supervisor(tmp_path, monkeypatch)
    events = []

    class Checkpoint:
        pid = 61240

        def poll(self):
            return 0

        def wait(self, *, timeout=None):
            events.append("wait")
            return 0

    monkeypatch.setattr(matrix_module.subprocess, "Popen", lambda *a, **k: events.append("launch") or Checkpoint())
    assert supervisor._start_checkpoint("periodic")
    assert supervisor._checkpoint("final")
    assert events == ["launch", "wait", "launch", "wait"]


def test_checkpoint_does_not_block_after_sigkill_reap_timeout(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    supervisor, _ = _controlled_supervisor(tmp_path, monkeypatch)
    signals: list[tuple[int, int]] = []

    class UnreapableCheckpoint:
        pid = 61236
        wait_count = 0

        def poll(self):
            return None

        def wait(self, *, timeout=None):
            self.wait_count += 1
            raise subprocess.TimeoutExpired("checkpoint", timeout)

    checkpoint = UnreapableCheckpoint()
    monkeypatch.setattr(
        matrix_module.subprocess,
        "Popen",
        lambda *_args, **_kwargs: checkpoint,
    )
    monkeypatch.setattr(
        matrix_module.os,
        "killpg",
        lambda pid, signal_number: signals.append((pid, signal_number)),
    )

    assert supervisor._checkpoint("periodic") is False
    assert signals == [
        (checkpoint.pid, matrix_module.signal.SIGTERM),
        (checkpoint.pid, matrix_module.signal.SIGKILL),
    ]
    assert checkpoint.wait_count == 3
    assert supervisor._checkpoint_process is None


def test_termination_kills_active_checkpoint_and_skips_new_ones(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    supervisor, _ = _controlled_supervisor(tmp_path, monkeypatch)
    signals: list[tuple[int, int]] = []

    class Checkpoint:
        pid = 61235

        def poll(self):
            return None

    supervisor._checkpoint_process = Checkpoint()
    monkeypatch.setattr(
        matrix_module.os,
        "killpg",
        lambda pid, signal_number: signals.append((pid, signal_number)),
    )

    supervisor.request_termination(matrix_module.signal.SIGTERM, None)

    assert signals == [(61235, matrix_module.signal.SIGTERM)]
    assert supervisor._checkpoint("final") is False


def test_selected_benchmark_revision_must_be_full_commit_and_paths_must_be_safe(
    tmp_path: Path,
) -> None:
    short_revision = _write_policy_config(
        tmp_path / "short",
        mutate=lambda payload: payload["benchmark_catalog"]["locomo"][
            "source"
        ].update(revision="main"),
    )
    config = load_run_config(short_revision)
    with pytest.raises(BenchmarkPreparationError, match="40-character"):
        prepare_selected_benchmarks(
            config,
            repository_root=tmp_path / "checkout",
        )

    for field, value in (("checkout_path", "../escape"),):
        path = _write_policy_config(
            tmp_path / field,
            mutate=lambda payload, field=field, value=value: payload[
                "benchmark_catalog"
            ]["locomo"]["source"].update({field: value}),
        )
        with pytest.raises(RunConfigError, match="safe relative path"):
            load_run_config(path)

    dataset_escape = _write_policy_config(
        tmp_path / "dataset",
        mutate=lambda payload: payload["benchmark_catalog"]["locomo"].update(
            dataset="../escape.json"
        ),
    )
    with pytest.raises(RunConfigError, match="safe relative path"):
        load_run_config(dataset_escape)


def test_generated_metadata_and_bytecode_are_ignored_and_untracked() -> None:
    ignore = (REPOSITORY_ROOT / ".gitignore").read_text(encoding="utf-8")
    for rule in (".DS_Store", "__MACOSX/", "__pycache__/", "*.py[cod]"):
        assert rule in ignore

    tracked = subprocess.run(
        [
            "git",
            "ls-files",
            "*.pyc",
            "*.pyo",
            "*.pyd",
            "**/__pycache__/**",
            "**/.DS_Store",
            "**/__MACOSX/**",
        ],
        cwd=REPOSITORY_ROOT,
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    assert tracked == ""
