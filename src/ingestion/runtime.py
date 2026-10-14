"""Method-independent ingestion orchestration."""

from __future__ import annotations

from dataclasses import replace
from datetime import datetime
from typing import Any

from src.ingestion.concurrent_runtime import run_cases_concurrently
from src.ingestion.contracts import (
    CacheMode,
    CaseIngestionContext,
    FailureDisposition,
    IngestionCaseInput,
    IngestionMethod,
    IngestionRunConfig,
)
from src.ingestion.deferred_runtime import run_cases_until_complete
from src.ingestion.errors import (
    CaseNeedsInterventionError,
    DeferredRetryLimitError,
    FatalIngestionRunError,
)
from src.ingestion.failure_reporting import append_case_failure_disposition
from src.ingestion.output import NullIngestionOutput
from src.ingestion.progress import StandardIngestionProgressReporter
from src.ingestion.results import CaseRunSummary
from src.ingestion.retry import (
    CaseRetryConfig,
    is_transient_exception,
    run_case_with_retry,
)


def run_ingestion(
    config: IngestionRunConfig,
    *,
    method: IngestionMethod,
) -> CaseRunSummary:
    """Run normalized ingestion cases through one explicitly selected method."""
    cases = config.cases
    output_root = config.output_root
    output = config.output or NullIngestionOutput()

    if not config.source.strip():
        raise ValueError("source is required")

    total_cases = len(cases)
    if total_cases == 0:
        return CaseRunSummary(0, 0, 0, 0, 0, metrics={})

    method_run = method.start_run(config)
    preflight = method_run.preflight(cases)
    cancellation_state = method_run.cancellation_state
    cancel_event = cancellation_state.fatal_event
    execution_metrics: dict[str, Any] = {}

    def process_case(
        case: IngestionCaseInput,
        case_index: int,
        total: int,
        worker_id: int | None = None,
    ):
        if cancel_event.is_set():
            raise FatalIngestionRunError("Ingestion run was cancelled.")

        resolved_worker_id = 0 if worker_id is None else worker_id
        client = config.create_worker_client(resolved_worker_id)
        case_dir = output_root / case.artifact_name
        case_dir.mkdir(parents=True, exist_ok=True)
        if config.mark_case_dirty is not None:
            config.mark_case_dirty(case, True)
        log_path = case_dir / "ingestion.log"
        with open(log_path, "a", encoding="utf-8") as log_file:
            log_file.write(
                f"\n\n===== INGEST RUN {datetime.now().isoformat()} =====\n"
            )

        def case_log(message: str) -> None:
            with open(log_path, "a", encoding="utf-8") as log_file:
                log_file.write(message + "\n")
            output.detail(message)

        progress = StandardIngestionProgressReporter(
            case_idx=case_index,
            total_cases=total,
            worker_id=worker_id,
            log_fn=case_log,
            output=output,
            case=case,
        )
        case_context = CaseIngestionContext(
            client=client,
            case_dir=case_dir,
            log_fn=case_log,
            progress=progress,
            output=output,
        )

        def operation():
            result = method_run.ingest_case(case, case_context)
            finalizer = getattr(method_run, "finalize_case_artifacts", None)
            if callable(finalizer):
                finalizer(case, result)
            method_run.accumulate_case_result(result)
            return result

        def on_retry(attempt: int, error: Exception, wait_time: float) -> None:
            output.case_retry(
                case_id=case.case_id,
                attempt=attempt,
                max_attempts=config.case_attempts,
                wait_seconds=wait_time,
                worker_id=worker_id,
                case_index=case_index,
                total=total,
            )

        return run_case_with_retry(
            operation,
            case_id=case.case_id,
            config=CaseRetryConfig(max_attempts=config.case_attempts),
            is_transient_fn=is_transient_exception,
            on_retry=on_retry,
        )

    def on_case_success(_case, result, completed=None, concurrent=False):
        if completed is not None:
            output.case_completed(
                completed=completed,
                total=total_cases,
                case_id=result.case_id,
                turns=result.processed_count,
                display_metrics=result.display_metrics,
            )
        output.case_settled(case_id=result.case_id, succeeded=True)
        if config.mark_case_dirty is not None:
            config.mark_case_dirty(_case, False)

    def on_case_failure(case, error, _completed=None, concurrent=False):
        if isinstance(
            error,
            (CaseNeedsInterventionError, DeferredRetryLimitError),
        ):
            disposition = FailureDisposition.TERMINAL_CASE
        else:
            disposition = method_run.classify_failure(error)
        if (
            not config.retry_failed_cases_until_complete
            and disposition is FailureDisposition.DEFER_CASE
        ):
            disposition = FailureDisposition.TERMINAL_CASE

        case_dir = output_root / case.artifact_name
        if case_dir.exists():
            append_case_failure_disposition(
                case_dir,
                disposition=disposition,
                error=error,
            )
        if disposition is FailureDisposition.DEFER_CASE:
            return
        output.case_failed(
            case_id=case.case_id,
            error=error,
            fatal=method_run.is_fatal_failure(error),
            include_traceback=not concurrent,
        )
        output.case_settled(case_id=case.case_id, succeeded=False)
        if config.mark_case_dirty is not None:
            config.mark_case_dirty(case, False)

    output.run_started(
        source=config.source,
        total_cases=total_cases,
        workers=config.total_workers,
        work_plan=preflight.work_plan,
        method_identity=preflight.method_identity,
    )

    execution_options = {
        "run_case": process_case,
        "max_workers": config.total_workers,
        "metrics": execution_metrics,
        "on_case_success": on_case_success,
        "on_case_failure": on_case_failure,
        "fail_fast": False,
        "is_fatal_exception": method_run.is_fatal_failure,
        "cancel_event": cancel_event,
        "cancellation_state": cancellation_state,
        "sequential_failure_message": (
            "Ingestion aborted due to case failure: {error}"
        ),
    }

    if config.retry_failed_cases_until_complete:
        outcome = run_cases_until_complete(
            cases,
            retry_config=config.deferred_retry_config,
            retry_state_path=output_root / "_deferred_retry_state.json",
            output=output,
            classify_failure=method_run.classify_failure,
            **execution_options,
        )
    else:
        outcome = run_cases_concurrently(cases, **execution_options)

    summary = replace(
        outcome.summary,
        metrics={
            **outcome.summary.metrics,
            **method_run.final_metrics(),
        },
    )
    output.run_completed(summary)
    return summary
