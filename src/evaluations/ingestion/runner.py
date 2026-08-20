from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
import threading
from typing import Callable, Dict, List, Mapping, MutableMapping, Optional, Sequence

from src.methods.tag_graph.ingestion.contracts import TurnInput
from src.evaluations.benchmarking.contracts import (
    BenchmarkCase,
    BenchmarkInteraction,
    InteractionIngestionResult,
    IngestionCaseResult,
)
from src.evaluations.ingestion.protocols import (
    CasePipelineFactory,
    TagGraphStoreFactory,
    IngestionProgressReporter,
)
from src.evaluations.benchmarking.note_identity import (
    format_note_prefix,
    resolve_note_ordinal,
)
from src.evaluations.ingestion.taggraph_store import find_existing_note
from src.evaluations.ingestion.formatting import (
    build_history_context,
    build_conversation_text,
    prepare_taggraph_response,
)
from src.evaluations.ingestion.rendering import InteractionRenderer, DefaultInteractionRenderer
from src.evaluations.ingestion.metrics import (
    empty_ingestion_metrics,
    extract_turn_ingestion_metrics,
)
from src.evaluations.ingestion.decision_audit import (
    decision_audit_path,
    build_decision_audit,
    write_decision_audit_atomic,
    load_decision_audit,
)


@dataclass(frozen=True)
class BenchmarkIngestionConfig:
    resume: bool = True
    candidate_free_tag: str = "system/no_memory_worthy_content"


class BenchmarkIngestionRunner:
    def __init__(
        self,
        *,
        pipeline_factory: CasePipelineFactory,
        store_factory: TagGraphStoreFactory,
        interaction_renderer: Optional[InteractionRenderer] = None,
        config: Optional[BenchmarkIngestionConfig] = None,
        progress_reporter: Optional[IngestionProgressReporter] = None,
        log_fn: Callable[[str], None] = print,
        cancel_event: threading.Event | None = None,
    ):
        self.pipeline_factory = pipeline_factory
        self.store_factory = store_factory
        self.interaction_renderer = interaction_renderer or DefaultInteractionRenderer()
        self.config = config or BenchmarkIngestionConfig()
        self.progress_reporter = progress_reporter
        self.log_fn = log_fn
        self.cancel_event = cancel_event

    def _raise_if_cancelled(self) -> None:
        if self.cancel_event is not None and self.cancel_event.is_set():
            from src.methods.tag_graph.ingestion.circuit_breaker import (
                CooperativeCancellationError,
            )

            raise CooperativeCancellationError(
                "Ingestion run cancellation was requested."
            )

    def ingest_case(
        self,
        case: BenchmarkCase,
        *,
        output_dir: Path,
    ) -> IngestionCaseResult:
        self._raise_if_cancelled()

        # 9. Validate case identity
        if not case.benchmark:
            raise ValueError("case.benchmark name must not be empty")
        if not case.case_id:
            raise ValueError("case.case_id must not be empty")

        # Create output directory
        output_dir.mkdir(parents=True, exist_ok=True)

        # 10. Initialize case resources once
        store = self.store_factory(output_dir)
        pipeline = self.pipeline_factory(case_dir=output_dir, log_fn=self.log_fn)

        day_counters: Dict[date, int] = {}
        previous_history_entry = "None"
        results = []
        metrics_acc = empty_ingestion_metrics()

        processed_count = 0
        skipped_count = 0

        if self.progress_reporter:
            self.progress_reporter.case_started(case)

        # 11. Process interactions in canonical order
        for idx, interaction in enumerate(case.interactions):
            self._raise_if_cancelled()
            if self.progress_reporter:
                self.progress_reporter.interaction_started(case, interaction, idx, len(case.interactions))

            # Render the canonical interaction
            rendered = self.interaction_renderer.render(interaction)

            # 12. Resolve the note prefix before pipeline execution
            ordinal = resolve_note_ordinal(interaction, day_counters)
            prefix = format_note_prefix(interaction.note_date, ordinal)

            matching_notes = sorted(p for p in output_dir.glob(f"{prefix}*.md") if p.is_file())
            if len(matching_notes) > 1:
                raise RuntimeError(
                    f"Integrity error: multiple notes matching prefix '{prefix}' found: {matching_notes}"
                )
            existing_note = matching_notes[0] if len(matching_notes) == 1 else None

            # 13. Preserve resume behavior backed by sidecar
            if self.config.resume and existing_note is not None:
                # Load and validate durable sidecar
                audit_path = decision_audit_path(output_dir, interaction.interaction_id)
                loaded_audit = load_decision_audit(
                    audit_path,
                    expected_benchmark=case.benchmark,
                    expected_case_id=case.case_id,
                    expected_interaction_id=interaction.interaction_id,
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
                previous_history_entry = rendered.history_entry

                res = InteractionIngestionResult(
                    interaction_id=interaction.interaction_id,
                    note_path=existing_note,
                    skipped_existing=True,
                    memory_worthy=memory_worthy,
                    stage_status=loaded_audit["stage_status"],
                    metrics=loaded_audit["metrics"],
                )
                results.append(res)
                if self.progress_reporter:
                    self.progress_reporter.interaction_completed(res)
                continue

            # Check for same-identity orphan when no note exists
            orphan_path = decision_audit_path(output_dir, interaction.interaction_id)
            if orphan_path.is_file():
                # Fail closed if orphan exists but is malformed / mismatched
                load_decision_audit(
                    orphan_path,
                    expected_benchmark=case.benchmark,
                    expected_case_id=case.case_id,
                    expected_interaction_id=interaction.interaction_id,
                    expected_note_prefix=prefix,
                )

            # Check for empty user text in the rendered prompt
            if not rendered.prompt_user_text:
                # 14. Preserve empty-user skip behavior
                continue

            # 17. Retrieve current ontology before each turn
            current_tags = store.current_tags()

            # 16. Construct TurnInput from rendered prompt fields and history
            turn = TurnInput(
                user_text=rendered.prompt_user_text,
                assistant_text=rendered.prompt_assistant_text,
                history_context=previous_history_entry,
            )

            # 18. Execute the Four-Pass Pipeline
            def turn_status_callback(
                stage,
                status,
                current=None,
                maximum=None,
            ):
                if not self.progress_reporter:
                    return
                if current is None or maximum is None:
                    self.progress_reporter.stage_status(interaction.interaction_id, stage, status)
                    return
                attempt_callback = getattr(
                    self.progress_reporter,
                    "stage_attempt",
                    None,
                )
                if attempt_callback is not None:
                    attempt_callback(
                        interaction.interaction_id,
                        stage,
                        status,
                        current,
                        maximum,
                    )

            turn_result = pipeline.process_turn(
                turn=turn,
                current_tags=current_tags,
                context_log=f"Case {case.case_id} Turn {interaction.interaction_id}",
                status_callback=turn_status_callback,
            )
            self._raise_if_cancelled()

            # 20. Apply candidate-free storage policy
            memory_worthy = turn_result.has_memory_worthy_content
            tags = turn_result.tags
            if not memory_worthy:
                cf_tag = self.config.candidate_free_tag
                tags = {
                    category: list(turn_result.tags.get(category, []))
                    for category in ("who", "what", "when", "where", "why", "extra")
                }
                tags["extra"] = [cf_tag]

            # 21. Prepare conversation markdown & response JSON using rendered output
            conversation_text = rendered.conversation_text
            response_json = prepare_taggraph_response(tags)

            stage_status = {
                "user_concepts": turn_result.stage_status.user_concepts,
                "assistant_concepts": turn_result.stage_status.assistant_concepts,
                "mapping": turn_result.stage_status.mapping,
                "pruning": turn_result.stage_status.pruning,
            }

            # Validate and project turn_result.metrics into fresh audit_metrics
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
                if stage_status["mapping"] != "skip" or stage_status["pruning"] != "skip":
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

            # 22. Build and atomically write audit before note creation
            audit_dict = build_decision_audit(
                benchmark=case.benchmark,
                case_id=case.case_id,
                interaction_id=interaction.interaction_id,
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

            # 23. Write the Note
            self._raise_if_cancelled()
            note_path = store.remember_turn(
                conversation_text=conversation_text,
                response_json=response_json,
                note_date=interaction.note_date,
                note_ordinal=ordinal,
            )

            # 24. Determine note path fallback
            if note_path is None:
                note_path = find_existing_note(output_dir, prefix)

            # 25. Update previous history only after successful write
            previous_history_entry = rendered.history_entry
            processed_count += 1

            # 19. Aggregate stage metrics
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
                interaction_id=interaction.interaction_id,
                note_path=note_path,
                skipped_existing=False,
                memory_worthy=memory_worthy,
                stage_status=stage_status,
                metrics=turn_result.metrics or {},
            )
            results.append(res)

            if self.progress_reporter:
                self.progress_reporter.interaction_completed(res)

        final_res = IngestionCaseResult(
            benchmark=case.benchmark,
            case_id=case.case_id,
            output_dir=output_dir,
            interactions=tuple(results),
            processed_count=processed_count,
            skipped_count=skipped_count,
            failed_count=0,
            metrics=metrics_acc,
        )

        if self.progress_reporter:
            self.progress_reporter.case_completed(final_res)

        return final_res
