"""Case runtime for the TagGraph four-pass ingestion method."""

from dataclasses import dataclass
from pathlib import Path
import threading
from typing import Callable, Mapping, Optional

from src.ingestion.contracts import (
    IngestionCaseInput,
    IngestionCaseResult,
    IngestionProgressSink,
    InteractionIngestionResult,
)
from src.ingestion.errors import CooperativeCancellationError
from src.ingestion.source_artifacts import source_exclusion_for_turn
from src.methods.tag_graph.ingestion.decision_audit import (
    build_decision_audit,
    decision_audit_path,
    load_decision_audit,
    load_source_exclusion_audit,
    write_decision_audit_atomic,
)
from src.methods.tag_graph.ingestion.formatting import (
    build_history_entry,
    build_stored_note_text,
    prepare_taggraph_response,
)
from src.methods.tag_graph.ingestion.metrics import (
    empty_ingestion_metrics,
    extract_turn_ingestion_metrics,
)
from src.methods.tag_graph.ingestion.runtime_protocols import (
    CasePipelineFactory,
    TagGraphStoreFactory,
)
from src.methods.tag_graph.ingestion.store import find_existing_note
from src.methods.tag_graph.ingestion.contracts import TurnInput
from src.methods.tag_graph.ingestion.evidence import (
    LONGMEMEVAL_EXPORT_SOURCE_FORMAT,
    PLAIN_SOURCE_FORMAT,
)


@dataclass(frozen=True)
class FourPassIngestionConfig:
    resume: bool = True
    candidate_free_tag: str = "system/no_memory_worthy_content"


class FourPassCaseRunner:
    """Executes four-pass dialogue turn ingestion for a single benchmark case."""

    def __init__(
        self,
        *,
        pipeline_factory: CasePipelineFactory,
        store_factory: TagGraphStoreFactory,
        config: Optional[FourPassIngestionConfig] = None,
        progress_reporter: Optional[IngestionProgressSink] = None,
        log_fn: Callable[[str], None] = print,
        cancel_event: threading.Event | None = None,
    ):
        self.pipeline_factory = pipeline_factory
        self.store_factory = store_factory
        self.config = config or FourPassIngestionConfig()
        self.progress_reporter = progress_reporter
        self.log_fn = log_fn
        self.cancel_event = cancel_event

    def _raise_if_cancelled(self) -> None:
        if self.cancel_event is not None and self.cancel_event.is_set():
            raise CooperativeCancellationError(
                "Ingestion run cancellation was requested."
            )

    def ingest_case(
        self,
        case: IngestionCaseInput,
        *,
        output_dir: Path,
    ) -> IngestionCaseResult:
        self._raise_if_cancelled()

        if not case.source:
            raise ValueError("case.source must not be empty")
        if not case.case_id:
            raise ValueError("case.case_id must not be empty")

        output_dir.mkdir(parents=True, exist_ok=True)

        store = self.store_factory(output_dir)
        pipeline = self.pipeline_factory(case_dir=output_dir, log_fn=self.log_fn)

        previous_history_entry = "None"
        results = []
        metrics_acc = empty_ingestion_metrics()

        processed_count = 0
        skipped_count = 0

        if self.progress_reporter:
            self.progress_reporter.case_started(case)

        for idx, interaction in enumerate(case.turns):
            self._raise_if_cancelled()
            if self.progress_reporter:
                self.progress_reporter.turn_started(
                    case, interaction, idx, len(case.turns)
                )

            if interaction.occurred_on is None:
                raise ValueError(
                    f"TagGraph turn {interaction.turn_id!r} requires occurred_on"
                )
            if interaction.ordinal is None or interaction.ordinal <= 0:
                raise ValueError(
                    f"TagGraph turn {interaction.turn_id!r} requires a positive ordinal"
                )
            ordinal = interaction.ordinal
            prefix = (
                f"{interaction.occurred_on.isoformat()}-{ordinal:03d}-"
            )

            matching_notes = sorted(
                p for p in output_dir.glob(f"{prefix}*.md") if p.is_file()
            )
            if len(matching_notes) > 1:
                raise RuntimeError(
                    f"Integrity error: multiple notes matching prefix '{prefix}' found: {matching_notes}"
                )
            existing_note = matching_notes[0] if len(matching_notes) == 1 else None

            exclusion = source_exclusion_for_turn(interaction)
            if exclusion is not None:
                if matching_notes:
                    raise RuntimeError(
                        "Excluded source has a stored note; reset the whole case "
                        "before continuing to preserve downstream history"
                    )
                loaded_audit = load_source_exclusion_audit(
                    case, interaction, output_dir, prefix
                ) if self.config.resume else None
                stage_status = dict.fromkeys(
                    ("user_concepts", "assistant_concepts", "mapping", "pruning"),
                    "skip",
                )
                audit_metrics = {"mapping": {}, "pruning": {}}
                if loaded_audit is None:
                    write_decision_audit_atomic(
                        output_dir,
                        build_decision_audit(
                            benchmark=case.source, case_id=case.case_id,
                            interaction_id=interaction.turn_id, note_prefix=prefix,
                            memory_worthy=False, stage_status=stage_status,
                            metrics=audit_metrics, source_exclusion=exclusion,
                        ),
                    )
                processed_count += 1
                skipped_count += int(loaded_audit is not None)
                metrics_acc["turns_zero_surviving_tags"] += 1
                # Preserve the preceding real context across generation artifacts.
                res = InteractionIngestionResult(
                    interaction_id=interaction.turn_id, note_path=None,
                    skipped_existing=loaded_audit is not None, memory_worthy=False,
                    stage_status=stage_status,
                    metrics={**audit_metrics, "source_exclusion": dict(exclusion)},
                )
                results.append(res)
                if self.progress_reporter:
                    self.progress_reporter.turn_completed(res)
                continue

            user_text = next(
                (m.content for m in interaction.messages if m.role == "user"),
                "",
            )
            assistant_text = next(
                (
                    m.content
                    for m in interaction.messages
                    if m.role == "assistant"
                ),
                "",
            )

            if self.config.resume and existing_note is not None:
                audit_path = decision_audit_path(output_dir, interaction.turn_id)
                loaded_audit = load_decision_audit(
                    audit_path,
                    expected_benchmark=case.source,
                    expected_case_id=case.case_id,
                    expected_interaction_id=interaction.turn_id,
                    expected_note_prefix=prefix,
                )

                turn_metrics = extract_turn_ingestion_metrics(loaded_audit["metrics"])
                map_metrics = loaded_audit["metrics"].get("mapping", {})
                prune_metrics = loaded_audit["metrics"].get("pruning", {})

                if map_metrics:
                    metrics_acc["pass3_proposed"] += map_metrics.get("proposed", 0)
                    metrics_acc["pass3_retained"] += map_metrics.get("retained", 0)
                    metrics_acc["pass3_discarded"] += map_metrics.get("discarded", 0)
                    metrics_acc["pass3_expected"] += map_metrics.get("expected_candidates", 0)
                    metrics_acc["pass3_lost"] += map_metrics.get("lost_candidates", 0)
                if prune_metrics:
                    metrics_acc["pass4_proposed"] += prune_metrics.get("proposed", 0)
                    metrics_acc["pass4_retained"] += prune_metrics.get("retained", 0)
                    metrics_acc["pass4_discarded"] += prune_metrics.get("discarded", 0)

                memory_worthy = loaded_audit["memory_worthy"]
                if not memory_worthy:
                    metrics_acc["turns_zero_surviving_tags"] += 1

                for k, v in turn_metrics.items():
                    metrics_acc[k] += v

                processed_count += 1
                skipped_count += 1
                previous_history_entry = build_history_entry(
                    interaction.messages, interaction.metadata
                )

                res = InteractionIngestionResult(
                    interaction_id=interaction.turn_id,
                    note_path=existing_note,
                    skipped_existing=True,
                    memory_worthy=memory_worthy,
                    stage_status=loaded_audit["stage_status"],
                    metrics=loaded_audit["metrics"],
                )
                results.append(res)
                if self.progress_reporter:
                    self.progress_reporter.turn_completed(res)
                continue

            orphan_path = decision_audit_path(output_dir, interaction.turn_id)
            if orphan_path.is_file():
                load_decision_audit(
                    orphan_path,
                    expected_benchmark=case.source,
                    expected_case_id=case.case_id,
                    expected_interaction_id=interaction.turn_id,
                    expected_note_prefix=prefix,
                )

            if not user_text and not assistant_text:
                continue

            current_tags = store.current_tags()

            turn = TurnInput(
                user_text=user_text,
                assistant_text=assistant_text,
                history_context=previous_history_entry,
                evidence_source_format=(
                    LONGMEMEVAL_EXPORT_SOURCE_FORMAT
                    if case.source == "longmemeval"
                    else PLAIN_SOURCE_FORMAT
                ),
            )

            active_stage = "pipeline"

            def turn_status_callback(
                stage,
                status,
                current=None,
                maximum=None,
            ):
                nonlocal active_stage
                active_stage = str(stage)
                if not self.progress_reporter:
                    return
                if current is None or maximum is None:
                    self.progress_reporter.stage_status(
                        interaction.turn_id, stage, status
                    )
                    return
                attempt_callback = getattr(
                    self.progress_reporter,
                    "stage_attempt",
                    None,
                )
                if attempt_callback is not None:
                    attempt_callback(
                        interaction.turn_id,
                        stage,
                        status,
                        current,
                        maximum,
                    )

            try:
                turn_result = pipeline.process_turn(
                    turn=turn,
                    current_tags=current_tags,
                    context_log=f"Case {case.case_id} Turn {interaction.turn_id}",
                    status_callback=turn_status_callback,
                )
            except Exception as error:
                # Deferred retries persist this marker.  It identifies the
                # last completed durable boundary (the preceding turn) plus
                # the blocked interaction/stage, while retaining the original
                # exception and its retry classification.
                stage = str(
                    getattr(
                        error,
                        "ingestion_stage",
                        getattr(error, "stage", active_stage),
                    )
                )
                setattr(
                    error,
                    "retry_progress_marker",
                    f"completed_turns={idx}",
                )
                setattr(
                    error,
                    "retry_blocked_identity",
                    f"turn={interaction.turn_id};stage={stage}",
                )
                try:
                    from src.llm.errors import LLMTransientError
                    failure_kind = (
                        "provider" if isinstance(error, LLMTransientError)
                        else "model_output"
                    )
                except ImportError:
                    failure_kind = "unknown"
                failure_kind = getattr(error, "retry_failure_kind", failure_kind)
                setattr(error, "retry_failure_kind", failure_kind)
                if getattr(error, "recovery_exhausted", False):
                    from src.ingestion.errors import CaseNeedsInterventionError
                    raise CaseNeedsInterventionError(
                        case_id=case.case_id,
                        no_progress_attempts=error.fresh_recovery_rounds + 1,
                        progress_marker=f"completed_turns={idx}",
                        blocked_identity=f"turn={interaction.turn_id};stage={stage}",
                        last_error=error,
                    ) from error
                raise
            self._raise_if_cancelled()

            memory_worthy = turn_result.has_memory_worthy_content
            tags = turn_result.tags
            if not memory_worthy:
                cf_tag = self.config.candidate_free_tag
                tags = {
                    category: list(turn_result.tags.get(category, []))
                    for category in ("who", "what", "when", "where", "why", "extra")
                }
                tags["extra"] = [cf_tag]

            conversation_text = build_stored_note_text(
                interaction.messages, interaction.metadata
            )
            response_json = prepare_taggraph_response(tags)

            stage_status = {
                "user_concepts": turn_result.stage_status.user_concepts,
                "assistant_concepts": turn_result.stage_status.assistant_concepts,
                "mapping": turn_result.stage_status.mapping,
                "pruning": turn_result.stage_status.pruning,
            }

            if not isinstance(turn_result.metrics, Mapping):
                raise ValueError(
                    f"turn_result.metrics must be a Mapping, got {type(turn_result.metrics)}"
                )

            raw_metrics = turn_result.metrics
            has_mapping = "mapping" in raw_metrics
            has_pruning = "pruning" in raw_metrics

            if has_mapping and not isinstance(raw_metrics["mapping"], Mapping):
                raise ValueError("mapping stage metrics must be a Mapping")

            if has_pruning and not isinstance(raw_metrics["pruning"], Mapping):
                raise ValueError("pruning stage metrics must be a Mapping")

            if has_mapping != has_pruning:
                raise ValueError(
                    "turn_result.metrics must contain either both 'mapping' and 'pruning' or neither"
                )

            if not has_mapping and not has_pruning:
                if memory_worthy:
                    raise ValueError(
                        "Memory-worthy result must provide both 'mapping' and 'pruning' stage metrics"
                    )
                if (
                    stage_status["mapping"] != "skip"
                    or stage_status["pruning"] != "skip"
                ):
                    raise ValueError(
                        "Absent mapping/pruning metrics allowed only when both mapping and pruning stage_status are 'skip'"
                    )
                mapping_stage = {}
                pruning_stage = {}
            else:
                mapping_stage = raw_metrics["mapping"]
                pruning_stage = raw_metrics["pruning"]

            audit_metrics = {
                "mapping": dict(mapping_stage),
                "pruning": dict(pruning_stage),
            }

            turn_metrics = extract_turn_ingestion_metrics(audit_metrics)

            audit_dict = build_decision_audit(
                benchmark=case.source,
                case_id=case.case_id,
                interaction_id=interaction.turn_id,
                note_prefix=prefix,
                memory_worthy=memory_worthy,
                stage_status=stage_status,
                metrics=audit_metrics,
            )

            write_decision_audit_atomic(
                output_dir,
                audit_dict,
                allow_replace_uncommitted=(existing_note is None),
            )

            self._raise_if_cancelled()
            note_path = store.remember_turn(
                conversation_text=conversation_text,
                response_json=response_json,
                note_date=interaction.occurred_on,
                note_ordinal=ordinal,
            )

            if note_path is None:
                note_path = find_existing_note(output_dir, prefix)

            previous_history_entry = build_history_entry(
                interaction.messages, interaction.metadata
            )
            processed_count += 1

            if turn_result.metrics:
                map_metrics = turn_result.metrics.get("mapping", {})
                prune_metrics = turn_result.metrics.get("pruning", {})
                if map_metrics:
                    metrics_acc["pass3_proposed"] += map_metrics.get("proposed", 0)
                    metrics_acc["pass3_retained"] += map_metrics.get("retained", 0)
                    metrics_acc["pass3_discarded"] += map_metrics.get("discarded", 0)
                    metrics_acc["pass3_expected"] += map_metrics.get("expected_candidates", 0)
                    metrics_acc["pass3_lost"] += map_metrics.get("lost_candidates", 0)
                if prune_metrics:
                    metrics_acc["pass4_proposed"] += prune_metrics.get("proposed", 0)
                    metrics_acc["pass4_retained"] += prune_metrics.get("retained", 0)
                    metrics_acc["pass4_discarded"] += prune_metrics.get("discarded", 0)

            if not memory_worthy:
                metrics_acc["turns_zero_surviving_tags"] += 1

            for k, v in turn_metrics.items():
                metrics_acc[k] += v

            res = InteractionIngestionResult(
                interaction_id=interaction.turn_id,
                note_path=note_path,
                skipped_existing=False,
                memory_worthy=memory_worthy,
                stage_status=stage_status,
                metrics=turn_result.metrics or {},
            )
            results.append(res)

            if self.progress_reporter:
                self.progress_reporter.turn_completed(res)

        ontology_size = len(store.current_tags())
        final_res = IngestionCaseResult(
            source=case.source,
            case_id=case.case_id,
            output_dir=output_dir,
            interactions=tuple(results),
            processed_count=processed_count,
            skipped_count=skipped_count,
            failed_count=0,
            metrics={
                **metrics_acc,
                "ontology_size": ontology_size,
            },
            display_metrics={"tags": ontology_size},
        )

        if self.progress_reporter:
            self.progress_reporter.case_completed(final_res)

        return final_res
