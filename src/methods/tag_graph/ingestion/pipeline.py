from types import MappingProxyType
from typing import Callable, List

from src.methods.tag_graph.ingestion.contracts import TurnInput, TurnIngestionResult, StageStatus
from src.methods.tag_graph.ingestion.stage_runner import IngestionStageRunner
from src.methods.tag_graph.ingestion.concepts import extract_user_concepts, extract_assistant_concepts
from src.methods.tag_graph.ingestion.mapping import map_concepts, enrich_mappings
from src.methods.tag_graph.ingestion.pruning import prune_mappings
from src.methods.tag_graph.ingestion.preference_tags import (
    retained_preference_tags,
)
from src.methods.tag_graph.ingestion.aliases import derive_turn_aliases
from src.methods.tag_graph.ingestion.structured_facts import StructuredFactSource
from src.methods.tag_graph.ingestion.structured_extraction import extract_structured_facts
from src.methods.tag_graph.ingestion.structured_candidates import structured_facts_to_candidates
from src.methods.tag_graph.ingestion.candidate_dedup import merge_structured_candidates
from src.methods.tag_graph.ingestion.structured_preservation import audit_turn_preservation
from src.methods.tag_graph.ingestion.structured_fact_gating import (
    gate_structured_facts,
    StructuredFactGateResult,
)
from src.methods.tag_graph.ingestion.validation import validate_extraction
from src.methods.tag_graph.ingestion.errors import IngestionInvariantError


def _extraction_metrics(result) -> dict:
    return {
        "status": result.extraction_status.value,
        "diagnostics": result.diagnostics.as_cache_dict(),
        "non_memory_tags": list(result.non_memory_tags),
    }


class FourPassIngestionPipeline:
    def __init__(
        self,
        *,
        runner: IngestionStageRunner,
        model_context_limit: int,
        model_output_limit: int,
        log_fn: Callable[[str], None] = print,
    ):
        self.runner = runner
        self.model_context_limit = model_context_limit
        self.model_output_limit = model_output_limit
        self.log_fn = log_fn

    def process_turn(self, *, turn: TurnInput, current_tags: List[str], context_log: str = "",
                     status_callback: Callable[[str, str], None] = None,
                     enable_deterministic_facts: bool = True) -> TurnIngestionResult:
        """Process one user-assistant turn through all four ingestion passes."""
        self.runner.progress_callback = status_callback
        # Pass 1 User concepts
        if status_callback and turn.user_text:
            status_callback("user_concepts", "running")
        user_res = extract_user_concepts(
            self.runner,
            user_text=turn.user_text,
            history_context=turn.history_context,
            source_format=turn.evidence_source_format,
            context_log=context_log,
            log_fn=self.log_fn
        )
        p1_status = "skip" if not turn.user_text else ("cache" if user_res.cached else "LIVE")
        if status_callback:
            status_callback("user_concepts", p1_status)

        # Pass 2 Assistant concepts
        if not turn.assistant_text:
            p2_status = "skip"
            assistant_res = extract_assistant_concepts(
                self.runner,
                user_text=turn.user_text,
                assistant_text="",
                source_format=turn.evidence_source_format,
                context_log=context_log,
                log_fn=self.log_fn,
            )
            assistant_res_concepts = assistant_res.concepts
            if status_callback:
                status_callback("assistant_concepts", "skip")
        else:
            if status_callback:
                status_callback("assistant_concepts", "running")
            assistant_res = extract_assistant_concepts(
                self.runner,
                user_text=turn.user_text,
                assistant_text=turn.assistant_text,
                source_format=turn.evidence_source_format,
                context_log=context_log,
                log_fn=self.log_fn
            )
            p2_status = "cache" if assistant_res.cached else "LIVE"
            assistant_res_concepts = assistant_res.concepts
            if status_callback:
                status_callback("assistant_concepts", p2_status)

        if enable_deterministic_facts:
            user_sf = extract_structured_facts(turn.user_text, StructuredFactSource.USER)
            assistant_sf = extract_structured_facts(turn.assistant_text,
                                                    StructuredFactSource.ASSISTANT) if turn.assistant_text else ()

            user_gate = gate_structured_facts(
                facts=user_sf,
                selected_candidates=user_res.concepts,
                source_text=turn.user_text,
                source=StructuredFactSource.USER,
            )
            asst_gate = (
                gate_structured_facts(
                    facts=assistant_sf,
                    selected_candidates=assistant_res_concepts,
                    source_text=turn.assistant_text,
                    source=StructuredFactSource.ASSISTANT,
                )
                if turn.assistant_text
                else StructuredFactGateResult(eligible_facts=(), diagnostics=())
            )

            det_user_res = structured_facts_to_candidates(user_gate.eligible_facts)
            det_asst_res = structured_facts_to_candidates(asst_gate.eligible_facts)

            user_merge = merge_structured_candidates(
                user_res.concepts,
                det_user_res.candidates,
                det_user_res.fact_by_candidate_id,
                StructuredFactSource.USER,
            )
            asst_merge = merge_structured_candidates(
                assistant_res_concepts,
                det_asst_res.candidates,
                det_asst_res.fact_by_candidate_id,
                StructuredFactSource.ASSISTANT,
            )

            candidates = list(user_merge.candidates) + list(asst_merge.candidates)

            combined_provenance = dict(user_merge.provenance)
            combined_provenance.update(asst_merge.provenance)

            combined_fact_map = dict(det_user_res.fact_by_candidate_id)
            combined_fact_map.update(det_asst_res.fact_by_candidate_id)

            combined_diagnostics = tuple(list(user_merge.merge_diagnostics) + list(asst_merge.merge_diagnostics))
            gate_diagnostics = tuple(list(user_gate.diagnostics) + list(asst_gate.diagnostics))
        else:
            candidates = list(user_res.concepts) + list(assistant_res_concepts)
            user_sf = ()
            assistant_sf = ()
            det_user_res = type('DetRes', (), {'candidates': (), 'fact_by_candidate_id': {}})()
            det_asst_res = type('DetRes', (), {'candidates': (), 'fact_by_candidate_id': {}})()
            combined_provenance = {}
            combined_fact_map = {}
            combined_diagnostics = ()
            gate_diagnostics = ()

        if not candidates:
            # Skip Passes 3 & 4
            empty_tags = {cat: [] for cat in ("who", "what", "when", "where", "why", "extra")}
            if status_callback:
                status_callback("mapping", "skip")
                status_callback("pruning", "skip")
            return TurnIngestionResult(
                user_concepts=user_res.concepts,
                assistant_concepts=assistant_res_concepts,
                candidates=[],
                mappings=[],
                proposed_mappings=[],
                tags=empty_tags,
                stage_status=StageStatus(
                    user_concepts=p1_status,
                    assistant_concepts=p2_status,
                    mapping="skip",
                    pruning="skip"
                ),
                metrics={
                    "extraction": {
                        "user": _extraction_metrics(user_res),
                        "assistant": _extraction_metrics(assistant_res),
                    },
                },
                has_memory_worthy_content=False,
                user_structured_facts=tuple(user_sf),
                assistant_structured_facts=tuple(assistant_sf),
                deterministic_candidates=tuple(list(det_user_res.candidates) + list(det_asst_res.candidates)),
                deterministic_fact_map=MappingProxyType(combined_fact_map),
                candidate_provenance=MappingProxyType(combined_provenance),
                merge_diagnostics=combined_diagnostics,
                structured_fact_gate_diagnostics=gate_diagnostics,
            )

        # Pass 3 Mapping
        if status_callback:
            status_callback("mapping", "running")
        map_res = map_concepts(
            self.runner,
            candidates=candidates,
            current_tags=current_tags,
            user_text=turn.user_text,
            assistant_text=turn.assistant_text,
            context_log=context_log,
            log_fn=self.log_fn
        )
        p3_status = "cache" if map_res.cached else "LIVE"
        if status_callback:
            status_callback("mapping", p3_status)

        proposed_mappings = enrich_mappings(map_res.mappings, candidates)

        # Pass 4 Pruning
        if not proposed_mappings:
            pruned_tags = {cat: [] for cat in ("who", "what", "when", "where", "why", "extra")}
            p4_status = "skip"
            if status_callback:
                status_callback("pruning", "skip")
        else:
            if status_callback:
                status_callback("pruning", "running")
            pruning_res = prune_mappings(
                self.runner,
                proposed_mappings=proposed_mappings,
                current_tags=current_tags,
                model_context_limit=self.model_context_limit,
                model_output_limit=self.model_output_limit,
                context_log=context_log,
                log_fn=self.log_fn,
            )
            p4_status = "cache" if pruning_res.cached else "LIVE"
            pruned_tags = {
                category: list(pruning_res.tags.get(category, []))
                for category in (
                    "who",
                    "what",
                    "when",
                    "where",
                    "why",
                    "extra",
                )
            }
            pruned_tags["extra"].extend(
                retained_preference_tags(
                    pruning_res.mappings,
                    candidates,
                )
            )
            if status_callback:
                status_callback("pruning", p4_status)

        validated_mapping = validate_extraction(pruned_tags)
        flat_tags = {
            cat: validated_mapping.get(cat, [])
            for cat in ("who", "what", "when", "where", "why", "extra")
        }

        has_any_tag = any(flat_tags.get(cat) for cat in ("who", "what", "when", "where", "why", "extra"))
        if not has_any_tag:
            error = IngestionInvariantError(
                f"Validated candidates ({len(candidates)}) produced no final tags"
            )
            self.runner.structural_failure_tracker.record_structural_failure(
                "pruning"
            )
            raise error

        metrics = {
            "extraction": {
                "user": _extraction_metrics(user_res),
                "assistant": _extraction_metrics(assistant_res),
            },
            "mapping": map_res.metrics,
            "pruning": pruning_res.metrics if proposed_mappings else {}
        }

        aliases = derive_turn_aliases(
            pruning_res.mappings if proposed_mappings else [],
            candidates,
        )

        preservation_diags = (
            audit_turn_preservation(
                proposed_mappings=proposed_mappings,
                retained_mappings=pruning_res.mappings if proposed_mappings else [],
                deterministic_fact_map=combined_fact_map,
                candidate_provenance=combined_provenance,
            )
            if combined_fact_map
            else ()
        )

        return TurnIngestionResult(
            user_concepts=user_res.concepts,
            assistant_concepts=assistant_res_concepts,
            candidates=candidates,
            mappings=map_res.mappings,
            proposed_mappings=proposed_mappings,
            tags=flat_tags,
            stage_status=StageStatus(
                user_concepts=p1_status,
                assistant_concepts=p2_status,
                mapping=p3_status,
                pruning=p4_status
            ),
            metrics=metrics,
            aliases=aliases,
            has_memory_worthy_content=True,
            user_structured_facts=tuple(user_sf),
            assistant_structured_facts=tuple(assistant_sf),
            deterministic_candidates=tuple(list(det_user_res.candidates) + list(det_asst_res.candidates)),
            deterministic_fact_map=MappingProxyType(combined_fact_map),
            candidate_provenance=MappingProxyType(combined_provenance),
            merge_diagnostics=combined_diagnostics,
            structured_preservation_diagnostics=preservation_diags,
            structured_fact_gate_diagnostics=gate_diagnostics,
        )
