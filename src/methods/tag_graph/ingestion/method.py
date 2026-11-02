"""TagGraph four-pass implementation of the neutral ingestion method contract."""

from __future__ import annotations

import threading
from typing import Any, Mapping

from src.ingestion.contracts import (
    CacheMode,
    CaseIngestionContext,
    FailureDisposition,
    IngestionCaseInput,
    IngestionCaseResult,
    IngestionMethod,
    IngestionMethodRun,
    IngestionPreflightResult,
    IngestionRunConfig,
)
from src.ingestion.errors import is_fatal_ingestion_exception
from src.methods.tag_graph.ingestion.decision_audit import (
    quarantine_inconsistent_cases_for_resume,
    repair_note_prefix_mismatches_for_resume,
    validate_sidecars_for_resume,
)
from src.methods.tag_graph.ingestion.identity import (
    compatible_extraction_prompt_hashes,
    extraction_policy_versions,
    extraction_prompt_hashes,
)
from src.methods.tag_graph.ingestion.failure_policy import classify_case_failure
from src.methods.tag_graph.ingestion.manifest import (
    apply_empty_manifest_recoveries,
    preflight_all_cases_for_resume,
    validate_and_write_ingestion_manifest,
)
from src.methods.tag_graph.ingestion.metrics import add_ingestion_metrics
from src.methods.tag_graph.ingestion.runtime import (
    FourPassCaseRunner,
    FourPassIngestionConfig,
)
from src.methods.tag_graph.ingestion.pipeline_factory import (
    create_case_ingestion_pipeline,
)
from src.methods.tag_graph.ingestion.settings import FourPassIngestionSettings
from src.methods.tag_graph.ingestion.store import FileTagGraphStore
from src.methods.tag_graph.ingestion.resume import build_resumable_work_plan
from src.methods.tag_graph.ingestion.circuit_breaker import (
    StructuralFailureTracker,
)
from src.methods.tag_graph.ingestion.artifact_retention import (
    compact_completed_case,
)
from src.methods.tag_graph.ingestion.contracts import FOUR_PASS_PIPELINE_VERSION


class FourPassIngestionMethod(IngestionMethod):
    """Four-pass extraction and tag-graph ingestion method."""

    name: str = "four-pass"
    pipeline_version: str = FOUR_PASS_PIPELINE_VERSION

    def __init__(
        self,
        settings: FourPassIngestionSettings,
        pipeline_version: str = FOUR_PASS_PIPELINE_VERSION,
    ) -> None:
        self.settings = settings
        self.pipeline_version = pipeline_version

    def start_run(
        self,
        config: IngestionRunConfig,
    ) -> IngestionMethodRun:
        return FourPassIngestionRun(
            config=config,
            settings=self.settings,
            pipeline_version=self.pipeline_version,
        )


class FourPassIngestionRun(IngestionMethodRun):
    """Run-wide state and behavior for four-pass ingestion."""

    def __init__(
        self,
        *,
        config: IngestionRunConfig,
        settings: FourPassIngestionSettings,
        pipeline_version: str = FOUR_PASS_PIPELINE_VERSION,
    ) -> None:
        self.config = config
        self.settings = settings
        self.pipeline_version = pipeline_version
        self.prompt_hashes: Mapping[str, str] = extraction_prompt_hashes()
        self.policy_versions: Mapping[str, str] = extraction_policy_versions()
        self.compatible_prompt_hashes = (
            compatible_extraction_prompt_hashes()
        )
        self.cancellation_state = StructuralFailureTracker(
            failure_limit=8,
            abort_on_threshold=(
                not config.retry_failed_cases_until_complete
            ),
        )
        self._metrics: dict[str, Any] = {}
        self._metrics_lock = threading.Lock()

    def preflight(
        self,
        cases: tuple[IngestionCaseInput, ...],
    ) -> IngestionPreflightResult:
        source_id = self.settings.source_identity
        rendering_mode = str(source_id.get("rendering_mode", "default"))
        input_modality = str(source_id.get("input_modality", "text"))
        note_identity_version = str(source_id.get("note_identity_version", "default"))

        empty_manifest_recoveries = preflight_all_cases_for_resume(
            cases=cases,
            base_out_dir=self.config.output_root,
            provider=self.settings.provider,
            model=self.settings.model,
            rendering_mode=rendering_mode,
            input_modality=input_modality,
            note_identity_version=note_identity_version,
            model_context_limit=self.settings.model_context_limit,
            model_output_limit=self.settings.model_output_limit,
            expected_pipeline_version=self.pipeline_version,
            expected_mode="four-pass",
            prompt_hashes=self.prompt_hashes,
            compatible_prompt_hashes=self.compatible_prompt_hashes,
            expected_policy_versions=self.policy_versions,
        )
        if self.config.retry_failed_cases_until_complete:
            repaired_prefixes = repair_note_prefix_mismatches_for_resume(
                cases=cases,
                base_out_dir=self.config.output_root,
            )
            if repaired_prefixes:
                output = self.config.output
                if output is not None:
                    output.warning(
                        "[RESUME REPAIR] Corrected note_prefix provenance in "
                        f"{repaired_prefixes} decision audit record(s)."
                    )
            quarantined_cases = (
                quarantine_inconsistent_cases_for_resume(
                    cases=cases,
                    base_out_dir=self.config.output_root,
                )
            )
            if quarantined_cases:
                output = self.config.output
                if output is not None:
                    case_ids = ", ".join(
                        str(record["case_id"])
                        for record in quarantined_cases[:10]
                    )
                    if len(quarantined_cases) > 10:
                        case_ids += f", ... (+{len(quarantined_cases) - 10})"
                    output.warning(
                        "[RESUME REPAIR] Quarantined complete state for "
                        f"{len(quarantined_cases)} inconsistent case(s); each "
                        "will restart at interaction 1. Cases: "
                        f"{case_ids}"
                    )
        validate_sidecars_for_resume(
            cases=cases,
            base_out_dir=self.config.output_root,
        )
        recovered_empty_manifests = apply_empty_manifest_recoveries(
            empty_manifest_recoveries or ()
        )
        if recovered_empty_manifests:
            output = self.config.output
            if output is not None:
                output.warning(
                    "[RESUME REPAIR] Reconstructed "
                    f"{recovered_empty_manifests} zero-byte ingestion manifest(s); "
                    "existing notes passed normal audit validation."
                )
        return IngestionPreflightResult(
            work_plan=build_resumable_work_plan(
                cases,
                output_root=self.config.output_root,
            ),
            method_identity={
                "pipeline_version": self.pipeline_version,
                "prompt_hashes": dict(self.prompt_hashes),
                "policy_versions": dict(self.policy_versions),
            },
        )

    def ingest_case(
        self,
        case: IngestionCaseInput,
        context: CaseIngestionContext,
    ) -> IngestionCaseResult:
        source_id = self.settings.source_identity
        rendering_mode = str(source_id.get("rendering_mode", "default"))
        input_modality = str(source_id.get("input_modality", "text"))
        note_identity_version = str(source_id.get("note_identity_version", "default"))

        validate_and_write_ingestion_manifest(
            case_dir=context.case_dir,
            case_id=case.case_id,
            benchmark=case.source,
            ingestion_mode="four-pass",
            pipeline_version=self.pipeline_version,
            prompt_hashes=self.prompt_hashes,
            rendering_mode=rendering_mode,
            input_modality=input_modality,
            note_identity_version=note_identity_version,
            provider=self.settings.provider,
            model=self.settings.model,
            resume=True,
            model_context_limit=self.settings.model_context_limit,
            model_output_limit=self.settings.model_output_limit,
            compatible_prompt_hashes=self.compatible_prompt_hashes,
            policy_versions=self.policy_versions,
        )

        def pipeline_factory(*, case_dir, log_fn):
            return create_case_ingestion_pipeline(
                llm=context.client,
                case_dir=case_dir,
                log_fn=log_fn,
                structural_failure_tracker=self.cancellation_state,
                no_cache=self.settings.cache_mode is CacheMode.DISABLED,
                refresh_cache=self.settings.cache_mode is CacheMode.REFRESH,
                provider_attempts=self.settings.provider_attempts,
                validation_attempts=self.settings.validation_attempts,
                retry_extraction_failures=self.config.retry_failed_cases_until_complete,
                fallback_exhausted_extraction_to_empty=(
                    self.config.fallback_exhausted_extraction_to_empty
                ),
                provider=self.settings.provider,
                model=self.settings.model,
                pipeline_version=self.pipeline_version,
                rendering_mode=rendering_mode,
                model_context_limit=self.settings.model_context_limit,
                model_output_limit=self.settings.model_output_limit,
            )

        def store_factory(case_dir):
            return FileTagGraphStore(case_dir, output=context.output)

        config = FourPassIngestionConfig(
            resume=True,
        )

        return FourPassCaseRunner(
            pipeline_factory=pipeline_factory,
            store_factory=store_factory,
            config=config,
            progress_reporter=context.progress,
            log_fn=context.log_fn,
            cancel_event=self.cancellation_state.fatal_event,
        ).ingest_case(case, output_dir=context.case_dir)

    def classify_failure(self, error: BaseException) -> FailureDisposition:
        if not isinstance(error, Exception):
            return FailureDisposition.FATAL_RUN
        return classify_case_failure(
            error,
            retry_extraction_failures=self.config.retry_failed_cases_until_complete,
        )

    def finalize_case_artifacts(
        self,
        case: IngestionCaseInput,
        result: IngestionCaseResult,
    ) -> None:
        compact_completed_case(
            result.output_dir,
            case_id=case.case_id,
            summary={
                "processed_count": result.processed_count,
                "skipped_count": result.skipped_count,
                "failed_count": result.failed_count,
                "metrics": dict(result.metrics),
            },
        )

    def is_fatal_failure(self, error: BaseException) -> bool:
        return (
            self.classify_failure(error) is FailureDisposition.FATAL_RUN
            or is_fatal_ingestion_exception(error)
        )

    def accumulate_case_result(
        self,
        result: IngestionCaseResult,
    ) -> None:
        with self._metrics_lock:
            add_ingestion_metrics(self._metrics, result.metrics)

    def final_metrics(self) -> Mapping[str, Any]:
        with self._metrics_lock:
            metrics = dict(self._metrics)
        metrics.update(
            structural_failures_total=(
                self.cancellation_state.total_failures
            ),
            structural_failures_by_stage=(
                self.cancellation_state.failures_by_stage
            ),
        )
        return metrics
