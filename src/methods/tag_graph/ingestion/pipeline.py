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
from src.methods.tag_graph.ingestion.validation import validate_extraction
from src.methods.tag_graph.ingestion.errors import StructuralResponseError


def _extraction_metrics(result) -> dict:
    return {
        "status": result.extraction_status.value,
        "diagnostics": result.diagnostics.as_cache_dict(),
    }


class FourPassIngestionPipeline:
    def __init__(self, *, runner: IngestionStageRunner, log_fn: Callable[[str], None] = print):
        self.runner = runner
        self.log_fn = log_fn

    def process_turn(self, *, turn: TurnInput, current_tags: List[str], context_log: str = "",
                     status_callback: Callable[[str, str], None] = None) -> TurnIngestionResult:
        """Process one user-assistant turn through all four ingestion passes."""
        self.runner.progress_callback = status_callback
        # Pass 1 User concepts
        if status_callback:
            status_callback("user_concepts", "running")
        user_res = extract_user_concepts(
            self.runner,
            user_text=turn.user_text,
            history_context=turn.history_context,
            context_log=context_log,
            log_fn=self.log_fn
        )
        p1_status = "cache" if user_res.cached else "LIVE"
        if status_callback:
            status_callback("user_concepts", p1_status)

        # Pass 2 Assistant concepts
        if not turn.assistant_text:
            p2_status = "skip"
            assistant_res = extract_assistant_concepts(
                self.runner,
                user_text=turn.user_text,
                assistant_text="",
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
                context_log=context_log,
                log_fn=self.log_fn
            )
            p2_status = "cache" if assistant_res.cached else "LIVE"
            assistant_res_concepts = assistant_res.concepts
            if status_callback:
                status_callback("assistant_concepts", p2_status)

        candidates = user_res.concepts + assistant_res_concepts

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
                has_memory_worthy_content=False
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
                context_log=context_log,
                log_fn=self.log_fn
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
            error = StructuralResponseError(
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
            has_memory_worthy_content=True
        )
