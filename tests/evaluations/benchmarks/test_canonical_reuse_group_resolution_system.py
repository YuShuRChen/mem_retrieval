"""Phase 8 Cross-Phase Group-Resolution System Regression Tests.

Validates the complete canonical-reuse workflow across sequential turns,
deterministic and model-resolved groups, protected splits, persistence,
metrics, audit, failure atomicity, resume, and full cache replay.
"""

from dataclasses import dataclass
from datetime import date, datetime
import json
import os
from pathlib import Path
import re
from typing import Any, Mapping, Sequence
from unittest.mock import MagicMock, patch

import pytest
from tests.ingestion_helpers import normalize_benchmark_case

from src.benchmarks.contracts import (
    BenchmarkCase,
    BenchmarkInteraction,
)
from src.ingestion.contracts import IngestionCaseResult
from src.benchmarks.note_identity import (
    format_note_prefix,
)
from src.methods.tag_graph.ingestion.cache import CasePromptCache
from src.methods.tag_graph.ingestion.decision_audit import (
    AUDIT_SCHEMA_VERSION,
    DecisionAuditError,
    build_decision_audit,
    decision_audit_path,
    load_decision_audit,
    validate_sidecars_for_resume,
    write_decision_audit_atomic,
)
from src.methods.tag_graph.ingestion.runtime import (
    FourPassIngestionConfig,
    FourPassCaseRunner,
)
from src.methods.tag_graph.ingestion.store import FileTagGraphStore
from src.methods.tag_graph.ingestion.canonical_reuse import (
    CANONICAL_ROOT_ALIASES,
)
import src.methods.tag_graph.ingestion.pruning as pruning_module
from src.methods.tag_graph.ingestion.tag_grouping import (
    ExistingGroupAlternative,
    GROUP_MAX_CANDIDATES,
    GROUP_MAX_EXISTING_PATHS,
    GROUP_MAX_PROPOSED_PATHS,
    ProposedExistingMatch,
    TagResolutionGroup,
    build_tag_resolution_groups,
    compute_group_key,
)
from src.methods.tag_graph.ingestion.circuit_breaker import StructuralFailureTracker
from src.methods.tag_graph.ingestion.contracts import (
    FOUR_PASS_PIPELINE_VERSION,
    TurnIngestionResult,
)
from src.methods.tag_graph.ingestion.errors import (
    GroupResolutionError,
    StructuralResponseError,
)
from src.methods.tag_graph.ingestion.extraction_contracts import (
    ExtractionFailure,
)
from src.methods.tag_graph.ingestion.group_resolution import (
    calculate_group_output_budget,
    resolve_tag_groups,
)
from src.methods.tag_graph.ingestion.pipeline import FourPassIngestionPipeline
from src.methods.tag_graph.ingestion.prompts import (
    format_group_resolution_prompt,
)
from src.methods.tag_graph.ingestion.stage_runner import IngestionStageRunner
from tests.methods.tag_graph.ingestion.test_helpers import ScriptedLLMClient


@dataclass
class RecordedStageCall:
    turn_id: str
    stage: str
    cache_stage: str
    request_label: str
    prompt: str
    cached: bool


class CallTrackingStageRunner(IngestionStageRunner):
    """Stage runner wrapper that records every stage invocation for ledger assertions."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.recorded_calls: list[RecordedStageCall] = []
        self.current_turn_id: str = ""

    def run(self, *args, **kwargs):
        stage = kwargs.get("stage", "")
        cache_stage = kwargs.get("cache_stage", "")
        request_label = kwargs.get("request_label", "")
        prompt = kwargs.get("prompt", "")
        res = super().run(*args, **kwargs)
        self.recorded_calls.append(
            RecordedStageCall(
                turn_id=self.current_turn_id,
                stage=stage,
                cache_stage=cache_stage,
                request_label=request_label,
                prompt=prompt,
                cached=res.cached,
            )
        )
        return res


def _extract_tags_from_note_text(note_text: str) -> list[str]:
    """Extract tag strings from note markdown header (e.g. #what:activity/pottery_relaxing)."""
    tags = []
    for line in note_text.splitlines():
        if line.startswith("#"):
            matches = re.findall(r"#\w+:([a-zA-Z0-9_/.]+)", line)
            for m in matches:
                if m != "n/a" and not m.startswith("preference/") and not m.startswith("alias:"):
                    tags.append(m)
    return tags


def _make_sample_case() -> BenchmarkCase:
    fixture_path = (
        Path(__file__).resolve().parent.parent.parent
        / "fixtures/benchmarks/canonical_reuse_group_resolution/sample_case.json"
    )
    data = json.loads(fixture_path.read_text(encoding="utf-8"))
    interactions = [
        BenchmarkInteraction(
            interaction_id=item["interaction_id"],
            source_id=item["source_id"],
            user_text=item["user_text"],
            assistant_text=item.get("assistant_text", ""),
            occurred_at=datetime.fromisoformat(item["occurred_at"]),
            note_date=date.fromisoformat(item["note_date"]),
        )
        for item in data["interactions"]
    ]
    return BenchmarkCase(
        benchmark=data["benchmark"],
        case_id=data["case_id"],
        display_name=data["display_name"],
        interactions=tuple(interactions),
    )


def _make_scripted_responses_7_turns() -> list[str]:
    """Programmed LLM responses for all four passes across the 7 sequential turns.

    Turn 1: pottery relaxing -> Pass 1, Pass 3 -> isolated new (0 Pass 4 LLM calls).
    Turn 2: pottery calming -> Pass 1, Pass 3, Pass 4 reuse_existing(pottery_relaxing).
    Turn 3: pottery relaxing & creative -> Pass 1, Pass 3, Pass 4 (1 group partitioned into 2 decisions).
    Turn 4: time/yesterday -> Pass 1, Pass 3 -> Pass 3 canonical root temporal/yesterday (0 Pass 4 LLM calls).
    Turn 5: exploring_forest & exploring_forests -> Pass 1, Pass 3, Pass 4 (1 group merged into 1).
    Turn 6: swimming_alone & swimming_alone_friend -> Pass 1, Pass 3, Pass 4 (1 group partitioned into 2).
    Turn 7: exact pottery yesterday -> Pass 1, Pass 3 -> exact_existing (0 Pass 4 LLM calls).
    """
    responses = []

    # Turn 1: "I love pottery class for relaxation."
    responses.append(json.dumps({"concepts": [{"type": "fact", "category": "what", "content": "pottery class for relaxation", "evidence": "pottery class for relaxation"}]}))
    responses.append(json.dumps({"mappings": [{"candidate_id": "u1", "category": "what", "tag": "activity/pottery_relaxing"}]}))

    # Turn 2: "Pottery is a calming hobby."
    responses.append(json.dumps({"concepts": [{"type": "fact", "category": "what", "content": "pottery is a calming hobby", "evidence": "pottery is a calming hobby"}]}))
    responses.append(json.dumps({"mappings": [{"candidate_id": "u1", "category": "what", "tag": "activity/pottery_calming"}]}))
    responses.append(json.dumps({"resolutions": [{"candidate_ids": ["u1"], "decision": "reuse_existing", "reason": "pottery calming relates to existing relaxation activity", "tag": "activity/pottery_relaxing"}]}))

    # Turn 3: "Pottery is relaxing and pottery is creative relaxation." (1 group partitioned into 2 decisions)
    responses.append(json.dumps({"concepts": [
        {"type": "fact", "category": "what", "content": "pottery is relaxing", "evidence": "pottery is relaxing"},
        {"type": "fact", "category": "what", "content": "pottery is creative relaxation", "evidence": "pottery is creative relaxation"},
    ]}))
    responses.append(json.dumps({"mappings": [
        {"candidate_id": "u1", "category": "what", "tag": "activity/pottery_relaxing"},
        {"candidate_id": "u2", "category": "what", "tag": "activity/pottery_creative_relaxation"},
    ]}))
    responses.append(json.dumps({"resolutions": [
        {"candidate_ids": ["u1"], "decision": "reuse_existing", "reason": "pottery relaxing relates to existing relaxation activity", "tag": "activity/pottery_relaxing"},
        {"candidate_ids": ["u2"], "decision": "retain_proposed", "reason": "pottery creative relaxation establishes new creative aspect", "tag": "activity/pottery_creative_relaxation"},
    ]}))

    # Turn 4: "I did pottery yesterday."
    responses.append(json.dumps({"concepts": [{"type": "fact", "category": "when", "content": "yesterday", "evidence": "yesterday"}]}))
    responses.append(json.dumps({"mappings": [{"candidate_id": "u1", "category": "when", "tag": "time/yesterday"}]}))

    # Turn 5: "I went exploring forest and exploring forests."
    responses.append(json.dumps({"concepts": [
        {"type": "fact", "category": "what", "content": "exploring forest", "evidence": "exploring forest"},
        {"type": "fact", "category": "what", "content": "exploring forests", "evidence": "exploring forests"},
    ]}))
    responses.append(json.dumps({"mappings": [
        {"candidate_id": "u1", "category": "what", "tag": "activity/exploring_forest"},
        {"candidate_id": "u2", "category": "what", "tag": "activity/exploring_forests"},
    ]}))
    responses.append(json.dumps({"resolutions": [
        {"candidate_ids": ["u1", "u2"], "decision": "retain_proposed", "reason": "merge morphological variations of forest exploration", "tag": "activity/exploring_forest"},
    ]}))

    # Turn 6: "I go swimming alone and I go swimming alone with friends." (1 group partitioned into 2 decisions)
    responses.append(json.dumps({"concepts": [
        {"type": "fact", "category": "what", "content": "swimming alone", "evidence": "swimming alone"},
        {"type": "fact", "category": "what", "content": "swimming alone with friends", "evidence": "swimming alone with friends"},
    ]}))
    responses.append(json.dumps({"mappings": [
        {"candidate_id": "u1", "category": "what", "tag": "activity/swimming_alone"},
        {"candidate_id": "u2", "category": "what", "tag": "activity/swimming_alone_friend"},
    ]}))
    responses.append(json.dumps({"resolutions": [
        {"candidate_ids": ["u1"], "decision": "retain_proposed", "reason": "preserve solo activity distinction", "tag": "activity/swimming_alone"},
        {"candidate_ids": ["u2"], "decision": "retain_proposed", "reason": "preserve social group activity distinction", "tag": "activity/swimming_alone_friend"},
    ]}))

    # Turn 7: "I did pottery yesterday again."
    responses.append(json.dumps({"concepts": [{"type": "fact", "category": "when", "content": "yesterday", "evidence": "yesterday"}]}))
    responses.append(json.dumps({"mappings": [{"candidate_id": "u1", "category": "when", "tag": "temporal/yesterday"}]}))

    return responses


def _make_pipeline_and_store_factories(
    client: ScriptedLLMClient,
    prompt_cache: CasePromptCache,
    tracking_runner: CallTrackingStageRunner | None = None,
):
    def pipeline_factory(*, case_dir: Path, log_fn=print):
        nonlocal tracking_runner
        if tracking_runner is None:
            stage_runner = IngestionStageRunner(
                llm=client,
                cache=prompt_cache,
                artifact_writer=MagicMock(),
                structural_failure_tracker=StructuralFailureTracker(),
                sleep_fn=lambda _: None,
            )
        else:
            stage_runner = tracking_runner
        return FourPassIngestionPipeline(
            runner=stage_runner,
            model_context_limit=65536,
            model_output_limit=32768,
            log_fn=log_fn,
        )

    def store_factory(case_dir: Path):
        return FileTagGraphStore(case_dir)

    return pipeline_factory, store_factory


def test_sequential_group_resolution_artifacts(tmp_path: Path):
    """Contract 1: Seven-turn sequential semantics — exact per-turn ledger asserting calls, request labels, stages, mappings, complete constructed groups and alternatives, decisions, metrics, tags, ontology, category preservation, and candidate conservation."""
    case = _make_sample_case()
    case_dir = tmp_path / "case_dir"
    cache_dir = tmp_path / "cache"
    case_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)

    prompt_cache = CasePromptCache(
        cache_dir,
        provider="openai",
        model="gpt-4o",
        pipeline_version=FOUR_PASS_PIPELINE_VERSION,
        rendering_mode="speaker_caption",
    )

    responses = _make_scripted_responses_7_turns()
    client = ScriptedLLMClient(responses)

    tracking_runner = CallTrackingStageRunner(
        llm=client,
        cache=prompt_cache,
        artifact_writer=MagicMock(),
        structural_failure_tracker=StructuralFailureTracker(),
        sleep_fn=lambda _: None,
    )

    pipeline_factory, store_factory = _make_pipeline_and_store_factories(client, prompt_cache, tracking_runner)
    runner = FourPassCaseRunner(
        pipeline_factory=pipeline_factory,
        store_factory=store_factory,
        config=FourPassIngestionConfig(resume=True),
    )

    captured_turn_results: list[TurnIngestionResult] = []
    captured_constructed_groups: list[list[TagResolutionGroup]] = []
    captured_ontology_snapshots: list[set[str]] = []

    # Wrap pipeline process_turn to track current turn ID and capture turn results/groups progression
    turn_counter = 0
    original_pf = pipeline_factory
    def wrapping_pf(*args, **kwargs):
        pipe = original_pf(*args, **kwargs)
        orig_pt = pipe.process_turn
        def wrapped_pt(*pt_args, **pt_kwargs):
            nonlocal turn_counter
            current_turn = f"turn_{turn_counter + 1}"
            tracking_runner.current_turn_id = current_turn
            turn_counter += 1
            t_res = orig_pt(*pt_args, **pt_kwargs)
            captured_turn_results.append(t_res)
            return t_res
        pipe.process_turn = wrapped_pt
        return pipe

    # Wrap resolve_tag_groups in pruning module to capture exact constructed groups input
    orig_resolve_tag_groups = pruning_module.resolve_tag_groups
    def wrapped_resolve_tag_groups(*args, **kwargs):
        groups = kwargs.get("groups", args[0] if args else [])
        captured_constructed_groups.append(list(groups))
        return orig_resolve_tag_groups(*args, **kwargs)

    original_sf = store_factory
    def wrapping_sf(case_dir: Path):
        st = original_sf(case_dir)
        orig_rt = st.remember_turn
        def wrapped_rt(*rt_args, **rt_kwargs):
            res = orig_rt(*rt_args, **rt_kwargs)
            captured_ontology_snapshots.append(set(st.current_tags()))
            return res
        st.remember_turn = wrapped_rt
        return st

    runner.pipeline_factory = wrapping_pf
    runner.store_factory = wrapping_sf

    with patch.object(pruning_module, "resolve_tag_groups", side_effect=wrapped_resolve_tag_groups):
        result = runner.ingest_case(normalize_benchmark_case(case), output_dir=case_dir)

    assert result.processed_count == 7
    assert result.skipped_count == 0
    assert result.failed_count == 0
    assert len(result.interactions) == 7
    assert len(captured_turn_results) == 7
    assert len(captured_constructed_groups) == 7

    # Complete exhaustive per-turn assertion ledger
    expected_ledger = [
        # Turn 1: isolated deterministic new
        {
            "turn_id": "turn_1",
            "expected_calls": [
                ("concepts", "concepts:pass_1_user_concepts:pass12_validation_v6:pass12_concepts_schema_v3:max_tokens=4096:temperature=0", "pass_1_user_concepts"),
                ("mappings", "", "pass_3_mapping_batch_1_of_1"),
            ],
            "expected_mappings": [
                {"candidate_id": "u1", "category": "what", "tag": "activity/pottery_relaxing"},
            ],
            "expected_groups": [
                {
                    "candidate_ids": ("u1",),
                    "proposed_tags": ("activity/pottery_relaxing",),
                    "existing_alternatives": (),
                    "deterministic_outcome": "isolated_new",
                }
            ],
            "pass3_rewrites": 0,
            "pass4_proposed_tags": 1,
            "pass4_resolution_groups": 1,
            "pass4_deterministic_groups": 1,
            "pass4_model_resolved_groups": 0,
            "pass4_final_tags": 1,
            "pass4_merged": 0,
            "pass4_reused_existing": 0,
            "pass4_created_new": 1,
            "note_tags": ["activity/pottery_relaxing"],
            "expected_ontology_nodes": {"activity", "activity/pottery_relaxing"},
            "decisions": [
                {
                    "outcome": "isolated_new",
                    "final_tag": "activity/pottery_relaxing",
                    "candidate_ids": ["u1"],
                    "model_checked": False,
                    "reason": "deterministic isolated proposed tag",
                },
            ],
        },
        # Turn 2: ambiguous group -> reuse_existing
        {
            "turn_id": "turn_2",
            "expected_calls": [
                ("concepts", "concepts:pass_1_user_concepts:pass12_validation_v6:pass12_concepts_schema_v3:max_tokens=4096:temperature=0", "pass_1_user_concepts"),
                ("mappings", "", "pass_3_mapping_batch_1_of_1"),
                ("pruning", "pruning_group", "pass_4_group_resolution_g1_of_1"),
            ],
            "expected_mappings": [
                {"candidate_id": "u1", "category": "what", "tag": "activity/pottery_calming"},
            ],
            "expected_groups": [
                {
                    "candidate_ids": ("u1",),
                    "proposed_tags": ("activity/pottery_calming",),
                    "existing_alternatives": (
                        ExistingGroupAlternative(
                            tag="activity/pottery_relaxing",
                            matches=(
                                ProposedExistingMatch(
                                    proposed_tag="activity/pottery_calming",
                                    score=7500,
                                    reasons=("same_root", "family:relax", "token:pottery"),
                                ),
                            ),
                        ),
                    ),
                    "deterministic_outcome": None,
                }
            ],
            "pass3_rewrites": 0,
            "pass4_proposed_tags": 1,
            "pass4_resolution_groups": 1,
            "pass4_deterministic_groups": 0,
            "pass4_model_resolved_groups": 1,
            "pass4_final_tags": 1,
            "pass4_merged": 0,
            "pass4_reused_existing": 1,
            "pass4_created_new": 0,
            "note_tags": ["activity/pottery_relaxing"],
            "expected_ontology_nodes": {"activity", "activity/pottery_relaxing"},
            "decisions": [
                {
                    "outcome": "reuse_existing",
                    "final_tag": "activity/pottery_relaxing",
                    "candidate_ids": ["u1"],
                    "model_checked": True,
                    "reason": "pottery calming relates to existing relaxation activity",
                },
            ],
        },
        # Turn 3: 1 similarity group partitioned into 2 decisions
        {
            "turn_id": "turn_3",
            "expected_calls": [
                ("concepts", "concepts:pass_1_user_concepts:pass12_validation_v6:pass12_concepts_schema_v3:max_tokens=4096:temperature=0", "pass_1_user_concepts"),
                ("mappings", "", "pass_3_mapping_batch_1_of_1"),
                ("pruning", "pruning_group", "pass_4_group_resolution_g1_of_1"),
            ],
            "expected_mappings": [
                {"candidate_id": "u1", "category": "what", "tag": "activity/pottery_relaxing"},
                {"candidate_id": "u2", "category": "what", "tag": "activity/pottery_creative_relaxation"},
            ],
            "expected_groups": [
                {
                    "candidate_ids": ("u1", "u2"),
                    "proposed_tags": ("activity/pottery_relaxing", "activity/pottery_creative_relaxation"),
                    "existing_alternatives": (
                        ExistingGroupAlternative(
                            tag="activity/pottery_relaxing",
                            matches=(
                                ProposedExistingMatch(
                                    proposed_tag="activity/pottery_relaxing",
                                    score=10000,
                                    reasons=("exact_match",),
                                ),
                                ProposedExistingMatch(
                                    proposed_tag="activity/pottery_creative_relaxation",
                                    score=7500,
                                    reasons=("same_root", "family:relax", "token:pottery"),
                                ),
                            ),
                        ),
                    ),
                    "deterministic_outcome": None,
                }
            ],
            "pass3_rewrites": 0,
            "pass4_proposed_tags": 2,
            "pass4_resolution_groups": 1,
            "pass4_deterministic_groups": 0,
            "pass4_model_resolved_groups": 1,
            "pass4_final_tags": 2,
            "pass4_merged": 0,
            "pass4_reused_existing": 1,
            "pass4_created_new": 1,
            "note_tags": ["activity/pottery_relaxing", "activity/pottery_creative_relaxation"],
            "expected_ontology_nodes": {"activity", "activity/pottery_relaxing", "activity/pottery_creative_relaxation"},
            "decisions": [
                {
                    "outcome": "reuse_existing",
                    "final_tag": "activity/pottery_relaxing",
                    "candidate_ids": ["u1"],
                    "model_checked": True,
                    "reason": "pottery relaxing relates to existing relaxation activity",
                },
                {
                    "outcome": "retain_proposed",
                    "final_tag": "activity/pottery_creative_relaxation",
                    "candidate_ids": ["u2"],
                    "model_checked": True,
                    "reason": "pottery creative relaxation establishes new creative aspect",
                },
            ],
        },
        # Turn 4: Pass-3 root rewrite time/yesterday -> temporal/yesterday (deterministic)
        {
            "turn_id": "turn_4",
            "expected_calls": [
                ("concepts", "concepts:pass_1_user_concepts:pass12_validation_v6:pass12_concepts_schema_v3:max_tokens=4096:temperature=0", "pass_1_user_concepts"),
                ("mappings", "", "pass_3_mapping_batch_1_of_1"),
            ],
            "expected_mappings": [
                {"candidate_id": "u1", "category": "when", "tag": "temporal/yesterday"},
            ],
            "expected_groups": [
                {
                    "candidate_ids": ("u1",),
                    "proposed_tags": ("temporal/yesterday",),
                    "existing_alternatives": (),
                    "deterministic_outcome": "isolated_new",
                }
            ],
            "pass3_rewrites": 1,
            "pass4_proposed_tags": 1,
            "pass4_resolution_groups": 1,
            "pass4_deterministic_groups": 1,
            "pass4_model_resolved_groups": 0,
            "pass4_final_tags": 1,
            "pass4_merged": 0,
            "pass4_reused_existing": 0,
            "pass4_created_new": 1,
            "note_tags": ["temporal/yesterday"],
            "expected_ontology_nodes": {"activity", "activity/pottery_relaxing", "activity/pottery_creative_relaxation", "temporal", "temporal/yesterday"},
            "decisions": [
                {
                    "outcome": "isolated_new",
                    "final_tag": "temporal/yesterday",
                    "candidate_ids": ["u1"],
                    "model_checked": False,
                    "reason": "deterministic isolated proposed tag",
                },
            ],
        },
        # Turn 5: 2 proposed forest variants merged to 1 path
        {
            "turn_id": "turn_5",
            "expected_calls": [
                ("concepts", "concepts:pass_1_user_concepts:pass12_validation_v6:pass12_concepts_schema_v3:max_tokens=4096:temperature=0", "pass_1_user_concepts"),
                ("mappings", "", "pass_3_mapping_batch_1_of_1"),
                ("pruning", "pruning_group", "pass_4_group_resolution_g1_of_1"),
            ],
            "expected_mappings": [
                {"candidate_id": "u1", "category": "what", "tag": "activity/exploring_forest"},
                {"candidate_id": "u2", "category": "what", "tag": "activity/exploring_forests"},
            ],
            "expected_groups": [
                {
                    "candidate_ids": ("u1", "u2"),
                    "proposed_tags": ("activity/exploring_forest", "activity/exploring_forests"),
                    "existing_alternatives": (),
                    "deterministic_outcome": None,
                }
            ],
            "pass3_rewrites": 0,
            "pass4_proposed_tags": 2,
            "pass4_resolution_groups": 1,
            "pass4_deterministic_groups": 0,
            "pass4_model_resolved_groups": 1,
            "pass4_final_tags": 1,
            "pass4_merged": 1,
            "pass4_reused_existing": 0,
            "pass4_created_new": 1,
            "note_tags": ["activity/exploring_forest"],
            "expected_ontology_nodes": {"activity", "activity/pottery_relaxing", "activity/pottery_creative_relaxation", "temporal", "temporal/yesterday", "activity/exploring_forest"},
            "decisions": [
                {
                    "outcome": "retain_proposed",
                    "final_tag": "activity/exploring_forest",
                    "candidate_ids": ["u1", "u2"],
                    "model_checked": True,
                    "reason": "merge morphological variations of forest exploration",
                },
            ],
        },
        # Turn 6: 1 over-inclusive group partitioned into 2 distinct protected tags
        {
            "turn_id": "turn_6",
            "expected_calls": [
                ("concepts", "concepts:pass_1_user_concepts:pass12_validation_v6:pass12_concepts_schema_v3:max_tokens=4096:temperature=0", "pass_1_user_concepts"),
                ("mappings", "", "pass_3_mapping_batch_1_of_1"),
                ("pruning", "pruning_group", "pass_4_group_resolution_g1_of_1"),
            ],
            "expected_mappings": [
                {"candidate_id": "u1", "category": "what", "tag": "activity/swimming_alone"},
                {"candidate_id": "u2", "category": "what", "tag": "activity/swimming_alone_friend"},
            ],
            "expected_groups": [
                {
                    "candidate_ids": ("u1", "u2"),
                    "proposed_tags": ("activity/swimming_alone", "activity/swimming_alone_friend"),
                    "existing_alternatives": (),
                    "deterministic_outcome": None,
                }
            ],
            "pass3_rewrites": 0,
            "pass4_proposed_tags": 2,
            "pass4_resolution_groups": 1,
            "pass4_deterministic_groups": 0,
            "pass4_model_resolved_groups": 1,
            "pass4_final_tags": 2,
            "pass4_merged": 0,
            "pass4_reused_existing": 0,
            "pass4_created_new": 2,
            "note_tags": ["activity/swimming_alone", "activity/swimming_alone_friend"],
            "expected_ontology_nodes": {"activity", "activity/pottery_relaxing", "activity/pottery_creative_relaxation", "temporal", "temporal/yesterday", "activity/exploring_forest", "activity/swimming_alone", "activity/swimming_alone_friend"},
            "decisions": [
                {
                    "outcome": "retain_proposed",
                    "final_tag": "activity/swimming_alone",
                    "candidate_ids": ["u1"],
                    "model_checked": True,
                    "reason": "preserve solo activity distinction",
                },
                {
                    "outcome": "retain_proposed",
                    "final_tag": "activity/swimming_alone_friend",
                    "candidate_ids": ["u2"],
                    "model_checked": True,
                    "reason": "preserve social group activity distinction",
                },
            ],
        },
        # Turn 7: exact existing match with temporal/yesterday (deterministic)
        {
            "turn_id": "turn_7",
            "expected_calls": [
                ("concepts", "concepts:pass_1_user_concepts:pass12_validation_v6:pass12_concepts_schema_v3:max_tokens=4096:temperature=0", "pass_1_user_concepts"),
                ("mappings", "", "pass_3_mapping_batch_1_of_1"),
            ],
            "expected_mappings": [
                {"candidate_id": "u1", "category": "when", "tag": "temporal/yesterday"},
            ],
            "expected_groups": [
                {
                    "candidate_ids": ("u1",),
                    "proposed_tags": ("temporal/yesterday",),
                    "existing_alternatives": (
                        ExistingGroupAlternative(
                            tag="temporal/yesterday",
                            matches=(
                                ProposedExistingMatch(
                                    proposed_tag="temporal/yesterday",
                                    score=10000,
                                    reasons=("exact_match",),
                                ),
                            ),
                        ),
                    ),
                    "deterministic_outcome": "exact_existing",
                }
            ],
            "pass3_rewrites": 0,
            "pass4_proposed_tags": 1,
            "pass4_resolution_groups": 1,
            "pass4_deterministic_groups": 1,
            "pass4_model_resolved_groups": 0,
            "pass4_final_tags": 1,
            "pass4_merged": 0,
            "pass4_reused_existing": 1,
            "pass4_created_new": 0,
            "note_tags": ["temporal/yesterday"],
            "expected_ontology_nodes": {"activity", "activity/pottery_relaxing", "activity/pottery_creative_relaxation", "temporal", "temporal/yesterday", "activity/exploring_forest", "activity/swimming_alone", "activity/swimming_alone_friend"},
            "decisions": [
                {
                    "outcome": "exact_existing",
                    "final_tag": "temporal/yesterday",
                    "candidate_ids": ["u1"],
                    "model_checked": False,
                    "reason": "deterministic match with existing tag temporal/yesterday",
                },
            ],
        },
    ]

    for idx, expected in enumerate(expected_ledger):
        interaction = case.interactions[idx]
        ir = result.interactions[idx]
        turn_res = captured_turn_results[idx]

        # 1. Interaction identity and state
        assert ir.interaction_id == expected["turn_id"]
        assert ir.skipped_existing is False
        assert ir.memory_worthy is True

        # 2. Assert exact stage calls and request labels
        turn_calls = [c for c in tracking_runner.recorded_calls if c.turn_id == expected["turn_id"]]
        assert len(turn_calls) == len(expected["expected_calls"]), f"Turn {expected['turn_id']} calls mismatch"
        for c_act, c_exp in zip(turn_calls, expected["expected_calls"]):
            assert c_act.stage == c_exp[0]
            assert c_act.cache_stage == c_exp[1]
            assert c_act.request_label == c_exp[2]
            assert c_act.cached is False

        # 3. Assert complete normalized Pass-3 mappings
        actual_mappings = turn_res.mappings
        expected_mappings = expected["expected_mappings"]
        assert len(actual_mappings) == len(expected_mappings), f"Turn {expected['turn_id']} mapping count mismatch"
        for act_m, exp_m in zip(actual_mappings, expected_mappings):
            assert act_m["candidate_id"] == exp_m["candidate_id"]
            assert act_m["category"] == exp_m["category"]
            assert act_m["tag"] == exp_m["tag"]

        # 4. Assert constructed groups (resolve_tag_groups input) and complete alternatives
        actual_groups_for_turn = captured_constructed_groups[idx]
        expected_groups = expected["expected_groups"]
        assert len(actual_groups_for_turn) == len(expected_groups), f"Turn {expected['turn_id']} constructed group count mismatch"
        for act_g, exp_g in zip(actual_groups_for_turn, expected_groups):
            assert act_g.candidate_ids == exp_g["candidate_ids"]
            assert act_g.proposed_tags == exp_g["proposed_tags"]
            assert act_g.existing_alternatives == exp_g["existing_alternatives"]
            assert act_g.deterministic_outcome == exp_g["deterministic_outcome"]

        # 5. Sidecar existence, loadability, and schema validation
        sidecar_p = decision_audit_path(case_dir, interaction.interaction_id)
        assert sidecar_p.exists(), f"Sidecar file for turn {interaction.interaction_id} MUST exist"

        expected_prefix = format_note_prefix(interaction.note_date, idx + 1)
        audit = load_decision_audit(
            sidecar_p,
            expected_benchmark=case.benchmark,
            expected_case_id=case.case_id,
            expected_interaction_id=interaction.interaction_id,
            expected_note_prefix=expected_prefix,
        )

        assert audit["pipeline_version"] == FOUR_PASS_PIPELINE_VERSION
        assert audit["benchmark"] == case.benchmark
        assert audit["case_id"] == case.case_id
        assert audit["interaction_id"] == expected["turn_id"]
        assert audit["note_prefix"] == expected_prefix
        assert audit["memory_worthy"] is True

        # 6. Mapping metrics & rewrites (asserting exact expected alias / preference states)
        m_map = audit["metrics"]["mapping"]
        assert m_map["discarded"] == 0
        assert m_map.get("canonical_root_rewrites", 0) == expected["pass3_rewrites"]
        if expected["pass3_rewrites"] > 0:
            assert CANONICAL_ROOT_ALIASES["time"] == "temporal"

        # Assert exact empty state for fact-only fixture (turn_res.aliases maps target canonical tags to alias lists)
        assert turn_res.aliases == {}, f"Turn {expected['turn_id']} fact-only fixture emitted unexpected aliases"
        assert turn_res.tags.get("extra", []) == [], f"Turn {expected['turn_id']} fact-only fixture emitted unexpected preference tags"

        # 7. Pruning metrics
        m_prun = audit["metrics"]["pruning"]
        assert m_prun["proposed_tags"] == expected["pass4_proposed_tags"]
        assert m_prun["resolution_groups"] == expected["pass4_resolution_groups"]
        assert m_prun["deterministic_groups"] == expected["pass4_deterministic_groups"]
        assert m_prun["model_resolved_groups"] == expected["pass4_model_resolved_groups"]
        assert m_prun["final_tags"] == expected["pass4_final_tags"]
        assert m_prun["merged"] == expected["pass4_merged"]
        assert m_prun["reused_existing"] == expected["pass4_reused_existing"]
        assert m_prun["created_new"] == expected["pass4_created_new"]

        # 8. Candidate conservation & decision assertions
        actual_decisions = m_prun["resolution_decisions"]
        assert len(actual_decisions) == len(expected["decisions"])

        covered_cids = []
        for d_act, d_exp in zip(actual_decisions, expected["decisions"]):
            assert d_act["outcome"] == d_exp["outcome"]
            assert d_act["final_tag"] == d_exp["final_tag"]
            assert list(d_act["candidate_ids"]) == d_exp["candidate_ids"]
            assert d_act["model_checked"] == d_exp["model_checked"]
            assert d_act["reason"] == d_exp["reason"]
            covered_cids.extend(d_act["candidate_ids"])

        # Candidate conservation: each mapping candidate covered exactly once
        expected_cids = [m["candidate_id"] for m in expected["expected_mappings"]]
        assert sorted(covered_cids) == sorted(expected_cids)

        # 9. Note tags & frontmatter
        note_files = [f for f in case_dir.glob(f"{expected_prefix}*.md") if f.name != "ontology.md"]
        assert len(note_files) == 1
        note_text = note_files[0].read_text(encoding="utf-8")
        parsed_tags = _extract_tags_from_note_text(note_text)
        assert parsed_tags == expected["note_tags"]

        # 10. Intermediate ontology state progression
        assert captured_ontology_snapshots[idx] == expected["expected_ontology_nodes"], f"Turn {expected['turn_id']} ontology mismatch"

        # 11. Sidecar privacy
        sidecar_text = sidecar_p.read_text(encoding="utf-8")
        assert interaction.user_text not in sidecar_text


def test_sequential_group_resolution_final_state(tmp_path: Path):
    """Contract 2: Final ontology integrity — 1 relaxing node, separate creative node, temporal-only root, forest identity, protected distinctions, exact note tags, and ontology reloadability."""
    case = _make_sample_case()
    case_dir = tmp_path / "case_dir"
    cache_dir = tmp_path / "cache"
    case_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)

    prompt_cache = CasePromptCache(
        cache_dir,
        provider="openai",
        model="gpt-4o",
        pipeline_version=FOUR_PASS_PIPELINE_VERSION,
        rendering_mode="speaker_caption",
    )

    responses = _make_scripted_responses_7_turns()
    client = ScriptedLLMClient(responses)

    pipeline_factory, store_factory = _make_pipeline_and_store_factories(client, prompt_cache)
    runner = FourPassCaseRunner(
        pipeline_factory=pipeline_factory,
        store_factory=store_factory,
        config=FourPassIngestionConfig(resume=True),
    )

    res = runner.ingest_case(normalize_benchmark_case(case), output_dir=case_dir)
    assert res.processed_count == 7

    # 1. Reload store from disk and verify exact final ontology state
    store = FileTagGraphStore(case_dir)
    tags = set(store.current_tags())

    expected_exact_tags = {
        "activity",
        "temporal",
        "activity/pottery_relaxing",
        "activity/pottery_creative_relaxation",
        "temporal/yesterday",
        "activity/exploring_forest",
        "activity/swimming_alone",
        "activity/swimming_alone_friend",
    }
    assert tags == expected_exact_tags, f"Ontology mismatch: expected {expected_exact_tags}, got {tags}"

    leaf_tags = {t for t in tags if "/" in t}
    expected_leaf_tags = {
        "activity/pottery_relaxing",
        "activity/pottery_creative_relaxation",
        "temporal/yesterday",
        "activity/exploring_forest",
        "activity/swimming_alone",
        "activity/swimming_alone_friend",
    }
    assert leaf_tags == expected_leaf_tags

    # Prohibited non-canonical and merged tags MUST NOT exist
    assert "time/yesterday" not in tags
    assert "activity/exploring_forests" not in tags
    assert "activity/pottery_calming" not in tags

    # 2. Exact note-tag dictionaries for all 7 notes
    expected_note_tags = [
        ["activity/pottery_relaxing"],
        ["activity/pottery_relaxing"],
        ["activity/pottery_relaxing", "activity/pottery_creative_relaxation"],
        ["temporal/yesterday"],
        ["activity/exploring_forest"],
        ["activity/swimming_alone", "activity/swimming_alone_friend"],
        ["temporal/yesterday"],
    ]

    note_files = sorted([f for f in case_dir.glob("*.md") if f.name != "ontology.md"])
    assert len(note_files) == 7
    for idx, note_file in enumerate(note_files):
        content = note_file.read_text(encoding="utf-8")
        parsed_tags = _extract_tags_from_note_text(content)
        assert parsed_tags == expected_note_tags[idx], f"Note {note_file.name} tags mismatch"
        # Verify every persisted tag resolves through the reloaded ontology
        for tag in parsed_tags:
            assert tag in tags, f"Tag {tag} from note {note_file.name} missing from reloaded ontology"

    # 3. Exact aggregate case metrics
    assert res.metrics["pass3_proposed"] == 10
    assert res.metrics["pass3_retained"] == 10
    assert res.metrics["pass3_discarded"] == 0
    assert res.metrics["pass3_expected"] == 10
    assert res.metrics["pass3_lost"] == 0
    assert res.metrics["pass3_canonical_root_rewrites"] == 1
    assert res.metrics["pass4_proposed"] == 10
    assert res.metrics["pass4_retained"] == 10
    assert res.metrics["pass4_discarded"] == 0
    assert res.metrics["pass4_proposed_tags"] == 10
    assert res.metrics["pass4_resolution_groups"] == 7
    assert res.metrics["pass4_deterministic_groups"] == 3
    assert res.metrics["pass4_model_resolved_groups"] == 4
    assert res.metrics["pass4_final_tags"] == 9
    assert res.metrics["pass4_merged"] == 1
    assert res.metrics["pass4_reused_existing"] == 3
    assert res.metrics["pass4_created_new"] == 6


def test_later_group_exhaustion_leaks_no_semantic_state(tmp_path: Path):
    """Contract 3: Later-group failure atomicity — failure on later group leaks zero notes, ontology nodes, aliases, preferences, sidecars, or completion markers."""
    case_dir = tmp_path / "case_dir"
    cache_dir = tmp_path / "cache"
    case_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)

    prompt_cache = CasePromptCache(
        cache_dir,
        provider="openai",
        model="gpt-4o",
        pipeline_version=FOUR_PASS_PIPELINE_VERSION,
        rendering_mode="speaker_caption",
    )

    # Establish pottery_relaxing first in turn 1
    init_case = BenchmarkCase(
        benchmark="canonical_reuse_benchmark",
        case_id="case_fail",
        display_name="Case Fail",
        interactions=(
            BenchmarkInteraction(
                interaction_id="t1",
                source_id="s1",
                user_text="I love pottery class for relaxation.",
                assistant_text="",
                occurred_at=datetime(2026, 8, 20, 10, 0),
                note_date=date(2026, 8, 20),
            ),
        ),
    )
    init_client = ScriptedLLMClient([
        json.dumps({"concepts": [{"type": "fact", "category": "what", "content": "pottery class for relaxation", "evidence": "pottery class for relaxation"}]}),
        json.dumps({"mappings": [{"candidate_id": "u1", "category": "what", "tag": "activity/pottery_relaxing"}]}),
    ])
    p_fac1, s_fac1 = _make_pipeline_and_store_factories(init_client, prompt_cache)
    runner1 = FourPassCaseRunner(pipeline_factory=p_fac1, store_factory=s_fac1, config=FourPassIngestionConfig(resume=True))
    res1 = runner1.ingest_case(
        normalize_benchmark_case(init_case), output_dir=case_dir
    )
    assert res1.processed_count == 1

    # Snapshot entire case_dir filesystem state after Turn 1
    def _snapshot_dir(d: Path) -> dict[str, bytes]:
        snap = {}
        for p in d.rglob("*"):
            if p.is_file():
                snap[str(p.relative_to(d))] = p.read_bytes()
        return snap

    snapshot_before_failure = _snapshot_dir(case_dir)

    # Turn 2: proposes 2 groups: Group 1 (pottery_calming -> reuse) succeeds, Group 2 (exploring_forest / forests) exhausts retries
    fail_case = BenchmarkCase(
        benchmark="canonical_reuse_benchmark",
        case_id="case_fail",
        display_name="Case Fail",
        interactions=(
            init_case.interactions[0],
            BenchmarkInteraction(
                interaction_id="t2",
                source_id="s2",
                user_text="Pottery is calming and I went exploring forest and exploring forests.",
                assistant_text="",
                occurred_at=datetime(2026, 8, 20, 11, 0),
                note_date=date(2026, 8, 20),
            ),
        ),
    )

    resp_p1 = json.dumps({"concepts": [
        {"type": "fact", "category": "what", "content": "pottery is calming", "evidence": "pottery is calming"},
        {"type": "fact", "category": "what", "content": "exploring forest", "evidence": "exploring forest"},
        {"type": "fact", "category": "what", "content": "exploring forests", "evidence": "exploring forests"},
    ]})
    resp_p3 = json.dumps({"mappings": [
        {"candidate_id": "u1", "category": "what", "tag": "activity/pottery_calming"},
        {"candidate_id": "u2", "category": "what", "tag": "activity/exploring_forest"},
        {"candidate_id": "u3", "category": "what", "tag": "activity/exploring_forests"},
    ]})
    resp_g1_valid = json.dumps({"resolutions": [{"candidate_ids": ["u1"], "decision": "reuse_existing", "reason": "both describe pottery as calming or relaxing", "tag": "activity/pottery_relaxing"}]})
    resp_g2_invalid = json.dumps({"resolutions": []})

    # Client for turn 2: Group 1 succeeds; Group 2 exhausts 3 retries
    fail_client = ScriptedLLMClient([resp_p1, resp_p3, resp_g1_valid, resp_g2_invalid, resp_g2_invalid, resp_g2_invalid])
    p_fac2, s_fac2 = _make_pipeline_and_store_factories(fail_client, prompt_cache)
    runner2 = FourPassCaseRunner(pipeline_factory=p_fac2, store_factory=s_fac2, config=FourPassIngestionConfig(resume=True))

    with pytest.raises((StructuralResponseError, GroupResolutionError, ExtractionFailure)):
        runner2.ingest_case(
            normalize_benchmark_case(fail_case), output_dir=case_dir
        )

    # Prove case_dir filesystem state after failure is 100% byte-identical to pre-turn snapshot
    snapshot_after_failure = _snapshot_dir(case_dir)
    assert snapshot_after_failure == snapshot_before_failure, "Case directory mutated after failed turn!"

    # Assert no aliases, preferences, or completion markers were committed
    assert not (case_dir / "preferences").exists()
    assert not (case_dir / "aliases").exists()
    assert not (case_dir / ".completion").exists()


def test_failed_turn_retry_commits_semantics_once(tmp_path: Path):
    """Contract 4: Retry of failed two-group turn — retrying the later-group exhaustion turn with valid second-group response commits semantics and counts metrics exactly once."""
    case_dir = tmp_path / "case_dir"
    cache_dir = tmp_path / "cache"
    case_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)

    prompt_cache = CasePromptCache(
        cache_dir,
        provider="openai",
        model="gpt-4o",
        pipeline_version=FOUR_PASS_PIPELINE_VERSION,
        rendering_mode="speaker_caption",
    )

    # Turn 1 establishes pottery_relaxing
    case = BenchmarkCase(
        benchmark="canonical_reuse_benchmark",
        case_id="case_retry_2groups",
        display_name="Case Retry 2 Groups",
        interactions=(
            BenchmarkInteraction(
                interaction_id="t1",
                source_id="s1",
                user_text="I love pottery class for relaxation.",
                assistant_text="",
                occurred_at=datetime(2026, 8, 20, 10, 0),
                note_date=date(2026, 8, 20),
            ),
            BenchmarkInteraction(
                interaction_id="t2",
                source_id="s2",
                user_text="Pottery is calming and I went exploring forest and exploring forests.",
                assistant_text="",
                occurred_at=datetime(2026, 8, 20, 11, 0),
                note_date=date(2026, 8, 20),
            ),
        ),
    )

    # Step 1: Ingest Turn 1 successfully
    t1_client = ScriptedLLMClient([
        json.dumps({"concepts": [{"type": "fact", "category": "what", "content": "pottery class for relaxation", "evidence": "pottery class for relaxation"}]}),
        json.dumps({"mappings": [{"candidate_id": "u1", "category": "what", "tag": "activity/pottery_relaxing"}]}),
    ])
    p_fac1, s_fac1 = _make_pipeline_and_store_factories(t1_client, prompt_cache)
    runner1 = FourPassCaseRunner(pipeline_factory=p_fac1, store_factory=s_fac1, config=FourPassIngestionConfig(resume=True))
    res1 = runner1.ingest_case(
        normalize_benchmark_case(
            BenchmarkCase(
                benchmark=case.benchmark,
                case_id=case.case_id,
                display_name=case.display_name,
                interactions=(case.interactions[0],),
            )
        ),
        output_dir=case_dir,
    )
    assert res1.processed_count == 1

    # Step 2: Attempt Turn 2 where Group 1 succeeds and Group 2 exhausts retries
    resp_p1 = json.dumps({"concepts": [
        {"type": "fact", "category": "what", "content": "pottery is calming", "evidence": "pottery is calming"},
        {"type": "fact", "category": "what", "content": "exploring forest", "evidence": "exploring forest"},
        {"type": "fact", "category": "what", "content": "exploring forests", "evidence": "exploring forests"},
    ]})
    resp_p3 = json.dumps({"mappings": [
        {"candidate_id": "u1", "category": "what", "tag": "activity/pottery_calming"},
        {"candidate_id": "u2", "category": "what", "tag": "activity/exploring_forest"},
        {"candidate_id": "u3", "category": "what", "tag": "activity/exploring_forests"},
    ]})
    resp_g1_valid = json.dumps({"resolutions": [{"candidate_ids": ["u1"], "decision": "reuse_existing", "reason": "both describe pottery as calming or relaxing", "tag": "activity/pottery_relaxing"}]})
    resp_g2_invalid = json.dumps({"resolutions": []})

    fail_client = ScriptedLLMClient([resp_p1, resp_p3, resp_g1_valid, resp_g2_invalid, resp_g2_invalid, resp_g2_invalid])
    p_fac2, s_fac2 = _make_pipeline_and_store_factories(fail_client, prompt_cache)
    runner2 = FourPassCaseRunner(pipeline_factory=p_fac2, store_factory=s_fac2, config=FourPassIngestionConfig(resume=True))

    with pytest.raises((StructuralResponseError, GroupResolutionError, ExtractionFailure)):
        runner2.ingest_case(normalize_benchmark_case(case), output_dir=case_dir)

    # Verify zero Turn 2 state leaked
    assert len([f for f in case_dir.glob("*.md") if f.name != "ontology.md"]) == 1
    assert len(list((case_dir / ".ingestion_audit").glob("*.json"))) == 1

    # Step 3: Retry Turn 2 with valid responses.
    # Note: Pass 1, Pass 3, and Group 1 were executed in Step 2; Group 1 response is already cached in prompt_cache.
    # Group 2 (which previously failed) now receives a valid resolution response.
    resp_g2_valid = json.dumps({"resolutions": [{"candidate_ids": ["u2", "u3"], "decision": "retain_proposed", "reason": "merge forest and forests", "tag": "activity/exploring_forest"}]})
    retry_client = ScriptedLLMClient([resp_p1, resp_p3, resp_g2_valid])
    p_fac3, s_fac3 = _make_pipeline_and_store_factories(retry_client, prompt_cache)
    runner3 = FourPassCaseRunner(pipeline_factory=p_fac3, store_factory=s_fac3, config=FourPassIngestionConfig(resume=True))

    res3 = runner3.ingest_case(normalize_benchmark_case(case), output_dir=case_dir)

    # Complete exact once-only semantic accounting
    assert res3.processed_count == 2
    assert res3.skipped_count == 1
    assert res3.failed_count == 0
    assert len([f for f in case_dir.glob("*.md") if f.name != "ontology.md"]) == 2
    assert len(list((case_dir / ".ingestion_audit").glob("*.json"))) == 2

    # Ontology contains exactly pottery_relaxing and exploring_forest
    reloaded_tags = set(FileTagGraphStore(case_dir).current_tags())
    assert reloaded_tags == {"activity", "activity/pottery_relaxing", "activity/exploring_forest"}

    assert res3.metrics["pass3_proposed"] == 4
    assert res3.metrics["pass3_retained"] == 4
    assert res3.metrics["pass3_discarded"] == 0
    assert res3.metrics["pass4_proposed_tags"] == 4
    assert res3.metrics["pass4_resolution_groups"] == 3
    assert res3.metrics["pass4_deterministic_groups"] == 1
    assert res3.metrics["pass4_model_resolved_groups"] == 2
    assert res3.metrics["pass4_final_tags"] == 3
    assert res3.metrics["pass4_merged"] == 1
    assert res3.metrics["pass4_reused_existing"] == 1
    assert res3.metrics["pass4_created_new"] == 2


def test_full_replay_is_byte_equivalent_and_provider_free(tmp_path: Path):
    """Contract 5: Full cache/sidecar replay — 0 provider calls, byte-equivalent artifacts (excluding timestamps), resume reuse, zero deterministic artifacts, and live/cache mapping/group equivalence."""
    case = _make_sample_case()
    case_dir1 = tmp_path / "case_dir1"
    case_dir2 = tmp_path / "case_dir2"
    cache_dir = tmp_path / "cache"
    case_dir1.mkdir(parents=True, exist_ok=True)
    case_dir2.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)

    prompt_cache = CasePromptCache(
        cache_dir,
        provider="openai",
        model="gpt-4o",
        pipeline_version=FOUR_PASS_PIPELINE_VERSION,
        rendering_mode="speaker_caption",
    )

    responses = _make_scripted_responses_7_turns()
    client1 = ScriptedLLMClient(responses)

    live_turn_mappings: list[list[dict]] = []
    live_constructed_groups: list[list[TagResolutionGroup]] = []
    live_pruning_mappings: list[list[dict]] = []

    def make_capturing_pipeline_factory(client_to_use, mappings_acc, groups_acc):
        def pipeline_factory(*, case_dir: Path, log_fn=print):
            stage_runner = IngestionStageRunner(
                llm=client_to_use,
                cache=prompt_cache,
                artifact_writer=MagicMock(),
                structural_failure_tracker=StructuralFailureTracker(),
                sleep_fn=lambda _: None,
            )
            pipe = FourPassIngestionPipeline(
                runner=stage_runner,
                model_context_limit=65536,
                model_output_limit=32768,
                log_fn=log_fn,
            )
            orig_pt = pipe.process_turn
            def wrapped_pt(*pt_args, **pt_kwargs):
                t_res = orig_pt(*pt_args, **pt_kwargs)
                mappings_acc.append(list(t_res.mappings))
                return t_res
            pipe.process_turn = wrapped_pt
            return pipe
        return pipeline_factory

    store_factory1 = lambda cd: FileTagGraphStore(cd)

    orig_resolve_tag_groups = pruning_module.resolve_tag_groups
    def wrapped_resolve_tag_groups_live(*args, **kwargs):
        groups = kwargs.get("groups", args[0] if args else [])
        prop_mappings = kwargs.get("proposed_mappings", args[1] if len(args) > 1 else [])
        live_constructed_groups.append(list(groups))
        live_pruning_mappings.append(list(prop_mappings))
        return orig_resolve_tag_groups(*args, **kwargs)

    runner1 = FourPassCaseRunner(
        pipeline_factory=make_capturing_pipeline_factory(client1, live_turn_mappings, live_constructed_groups),
        store_factory=store_factory1,
        config=FourPassIngestionConfig(resume=True),
    )

    with patch.object(pruning_module, "resolve_tag_groups", side_effect=wrapped_resolve_tag_groups_live):
        res1 = runner1.ingest_case(normalize_benchmark_case(case), output_dir=case_dir1)
    assert res1.processed_count == 7

    # 1. Assert deterministic groups produced ZERO pruning cache artifacts using production outputs
    for turn_idx, label in [(0, "Turn 1"), (3, "Turn 4"), (6, "Turn 7")]:
        det_group = live_constructed_groups[turn_idx][0]
        det_mappings = live_pruning_mappings[turn_idx]
        assert det_group.deterministic_outcome is not None, f"{label} group must be deterministic"
        det_prompt = format_group_resolution_prompt(group=det_group, proposed_mappings=det_mappings)
        det_cache_path = prompt_cache.path_for(det_prompt, stage="pruning_group")
        assert not det_cache_path.exists(), f"Deterministic {label} group must NOT create a pruning cache artifact!"

    # Exactly 18 total prompt cache files exist (14 concepts/mappings across 7 turns + 4 model-resolved pruning groups for Turns 2, 3, 5, 6)
    total_cache_files = list(cache_dir.glob("*.json"))
    assert len(total_cache_files) == 18

    # Mode A: Replay with resume=True on case_dir1 with a DEAD client (verifying reuse of committed sidecars)
    dead_client_resume = ScriptedLLMClient([RuntimeError("Provider MUST NOT be called on resume replay!")])
    pipeline_factory_res, store_factory_res = _make_pipeline_and_store_factories(dead_client_resume, prompt_cache)
    runner_resume = FourPassCaseRunner(
        pipeline_factory=pipeline_factory_res,
        store_factory=store_factory_res,
        config=FourPassIngestionConfig(resume=True),
    )
    res_resume = runner_resume.ingest_case(normalize_benchmark_case(case), output_dir=case_dir1)

    assert dead_client_resume.call_count == 0
    assert res_resume.processed_count == 7
    assert res_resume.skipped_count == 7
    assert res_resume.failed_count == 0
    assert res_resume.metrics == res1.metrics, "Resume must not double-count aggregate metrics"

    # Mode B: Replay into fresh case_dir2 with resume=False from populated prompt_cache
    dead_client = ScriptedLLMClient([RuntimeError("Provider MUST NOT be called on cache replay!")])
    replay_turn_mappings: list[list[dict]] = []
    replay_constructed_groups: list[list[TagResolutionGroup]] = []

    def wrapped_resolve_tag_groups_replay(*args, **kwargs):
        groups = kwargs.get("groups", args[0] if args else [])
        replay_constructed_groups.append(list(groups))
        return orig_resolve_tag_groups(*args, **kwargs)

    runner2 = FourPassCaseRunner(
        pipeline_factory=make_capturing_pipeline_factory(dead_client, replay_turn_mappings, replay_constructed_groups),
        store_factory=store_factory1,
        config=FourPassIngestionConfig(resume=False),
    )

    with patch.object(pruning_module, "resolve_tag_groups", side_effect=wrapped_resolve_tag_groups_replay):
        res2 = runner2.ingest_case(normalize_benchmark_case(case), output_dir=case_dir2)

    assert dead_client.call_count == 0, "Zero provider calls MUST be made on cache replay"
    assert res2.processed_count == 7
    assert res2.metrics == res1.metrics

    # 2. Live vs Cache normalized mappings and groups comparison (including full alternatives)
    assert len(replay_turn_mappings) == len(live_turn_mappings) == 7
    assert replay_turn_mappings == live_turn_mappings, "Replay normalized mappings MUST match live mappings exactly"

    assert len(replay_constructed_groups) == len(live_constructed_groups) == 7
    for turn_idx, (live_g_list, replay_g_list) in enumerate(zip(live_constructed_groups, replay_constructed_groups)):
        assert len(live_g_list) == len(replay_g_list)
        for g_live, g_rep in zip(live_g_list, replay_g_list):
            assert g_live.group_key == g_rep.group_key
            assert g_live.candidate_ids == g_rep.candidate_ids
            assert g_live.proposed_tags == g_rep.proposed_tags
            assert g_live.existing_alternatives == g_rep.existing_alternatives
            assert g_live.deterministic_outcome == g_rep.deterministic_outcome

    # 3. Artifact equivalence (notes, ontology.md, .ingestion_audit sidecars)
    notes1 = sorted([f for f in case_dir1.glob("*.md") if f.name != "ontology.md"])
    notes2 = sorted([f for f in case_dir2.glob("*.md") if f.name != "ontology.md"])
    assert len(notes1) == len(notes2) == 7

    for n1, n2 in zip(notes1, notes2):
        assert n1.name == n2.name
        assert n1.read_text(encoding="utf-8") == n2.read_text(encoding="utf-8")

    ont1 = case_dir1 / "ontology.md"
    ont2 = case_dir2 / "ontology.md"
    assert ont1.exists() and ont2.exists()
    assert ont1.read_text(encoding="utf-8") == ont2.read_text(encoding="utf-8")

    audits1 = sorted(list((case_dir1 / ".ingestion_audit").glob("*.json")))
    audits2 = sorted(list((case_dir2 / ".ingestion_audit").glob("*.json")))
    assert len(audits1) == len(audits2) == 7

    for a1, a2 in zip(audits1, audits2):
        assert a1.name == a2.name
        audit1 = json.loads(a1.read_text(encoding="utf-8"))
        audit2 = json.loads(a2.read_text(encoding="utf-8"))
        # Documented difference: stage_status reflects LIVE vs cache execution
        assert set(audit1["stage_status"].values()).issubset({"LIVE", "cache", "skip"})
        assert set(audit2["stage_status"].values()).issubset({"cache", "skip"})
        audit1.pop("stage_status", None)
        audit2.pop("stage_status", None)
        assert audit1 == audit2


def test_one_group_invalidation_preserves_unrelated_cache(tmp_path: Path):
    """Contract 6: Local invalidation with ordinal stability — changing Group B invalidates only Group B cache while Group A remains valid even when an earlier group is inserted."""
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    prompt_cache = CasePromptCache(
        cache_dir,
        provider="openai",
        model="gpt-4o",
        pipeline_version=FOUR_PASS_PIPELINE_VERSION,
        rendering_mode="speaker_caption",
    )

    # 1. Construct Group A (pottery calming -> reuse pottery_relaxing) and Group B (exploring forest & forests)
    group_a_prop = [
        {"candidate_id": "u1", "candidate_content": "pottery is a calming hobby", "candidate_type": "fact", "category": "what", "tag": "activity/pottery_calming"},
    ]
    group_a_alts = (
        ExistingGroupAlternative(
            tag="activity/pottery_relaxing",
            matches=(ProposedExistingMatch(proposed_tag="activity/pottery_calming", score=7500, reasons=("same_root", "token:calm")),),
        ),
    )
    group_a_temp = TagResolutionGroup(
        group_key="",
        candidate_ids=("u1",),
        proposed_tags=("activity/pottery_calming",),
        existing_alternatives=group_a_alts,
        deterministic_outcome=None,
    )
    group_a_key = compute_group_key(group_a_temp, group_a_prop)
    group_a = TagResolutionGroup(
        group_key=group_a_key,
        candidate_ids=group_a_temp.candidate_ids,
        proposed_tags=group_a_temp.proposed_tags,
        existing_alternatives=group_a_temp.existing_alternatives,
        deterministic_outcome=None,
    )

    group_b_prop = [
        {"candidate_id": "u2", "candidate_content": "exploring forest", "candidate_type": "fact", "category": "what", "tag": "activity/exploring_forest"},
        {"candidate_id": "u3", "candidate_content": "exploring forests", "candidate_type": "fact", "category": "what", "tag": "activity/exploring_forests"},
    ]
    group_b_temp = TagResolutionGroup(
        group_key="",
        candidate_ids=("u2", "u3"),
        proposed_tags=("activity/exploring_forest", "activity/exploring_forests"),
        existing_alternatives=(),
        deterministic_outcome=None,
    )
    group_b_key = compute_group_key(group_b_temp, group_b_prop)
    group_b = TagResolutionGroup(
        group_key=group_b_key,
        candidate_ids=group_b_temp.candidate_ids,
        proposed_tags=group_b_temp.proposed_tags,
        existing_alternatives=group_b_temp.existing_alternatives,
        deterministic_outcome=None,
    )

    # Initial Run 1: Resolve [group_a, group_b] with call tracking
    resp_a = json.dumps({"resolutions": [{"candidate_ids": ["u1"], "decision": "reuse_existing", "reason": "pottery calming reuses pottery relaxing", "tag": "activity/pottery_relaxing"}]})
    resp_b = json.dumps({"resolutions": [{"candidate_ids": ["u2", "u3"], "decision": "retain_proposed", "reason": "merge forest and forests", "tag": "activity/exploring_forest"}]})

    client1 = ScriptedLLMClient([resp_a, resp_b])
    tracking_runner1 = CallTrackingStageRunner(
        llm=client1,
        cache=prompt_cache,
        artifact_writer=MagicMock(),
        structural_failure_tracker=MagicMock(),
        sleep_fn=lambda _: None,
    )

    res1 = resolve_tag_groups(
        groups=[group_a, group_b],
        proposed_mappings=group_a_prop + group_b_prop,
        current_tags=["activity/pottery_relaxing"],
        stage_runner=tracking_runner1,
        model_context_limit=65536,
        model_output_limit=32768,
    )
    assert client1.call_count == 2
    assert res1.cached is False

    # Prove Run 1 captured g1_of_2 for Group A and g2_of_2 for Group B
    assert len(tracking_runner1.recorded_calls) == 2
    assert tracking_runner1.recorded_calls[0].request_label == "pass_4_group_resolution_g1_of_2"
    assert tracking_runner1.recorded_calls[0].cached is False
    assert tracking_runner1.recorded_calls[1].request_label == "pass_4_group_resolution_g2_of_2"
    assert tracking_runner1.recorded_calls[1].cached is False

    group_a_prompt = format_group_resolution_prompt(group=group_a, proposed_mappings=group_a_prop)
    group_b_prompt = format_group_resolution_prompt(group=group_b, proposed_mappings=group_b_prop)
    group_a_cache_path = prompt_cache.path_for(group_a_prompt, stage="pruning_group")
    group_b_cache_path = prompt_cache.path_for(group_b_prompt, stage="pruning_group")
    assert group_a_cache_path.exists()
    assert group_b_cache_path.exists()
    group_a_cache_bytes_before = group_a_cache_path.read_bytes()

    # 2. Mutate ONLY Group B's semantic content (exploring deep forest) -> Group B key, prompt, and cache path change
    group_b_prop_mut = [
        {"candidate_id": "u2", "candidate_content": "exploring deep forest", "candidate_type": "fact", "category": "what", "tag": "activity/exploring_deep_forest"},
        {"candidate_id": "u3", "candidate_content": "exploring deep forests", "candidate_type": "fact", "category": "what", "tag": "activity/exploring_deep_forests"},
    ]
    group_b_temp_mut = TagResolutionGroup(
        group_key="",
        candidate_ids=("u2", "u3"),
        proposed_tags=("activity/exploring_deep_forest", "activity/exploring_deep_forests"),
        existing_alternatives=(),
        deterministic_outcome=None,
    )
    group_b_key_mut = compute_group_key(group_b_temp_mut, group_b_prop_mut)
    assert group_b_key_mut != group_b_key, "Mutated Group B must produce a new distinct group_key"

    group_b_mut = TagResolutionGroup(
        group_key=group_b_key_mut,
        candidate_ids=group_b_temp_mut.candidate_ids,
        proposed_tags=group_b_temp_mut.proposed_tags,
        existing_alternatives=group_b_temp_mut.existing_alternatives,
        deterministic_outcome=None,
    )

    group_b_prompt_mut = format_group_resolution_prompt(group=group_b_mut, proposed_mappings=group_b_prop_mut)
    group_b_cache_path_mut = prompt_cache.path_for(group_b_prompt_mut, stage="pruning_group")
    assert group_b_cache_path_mut != group_b_cache_path, "Mutated Group B cache path must differ from original"

    resp_b_mut = json.dumps({"resolutions": [{"candidate_ids": ["u2", "u3"], "decision": "retain_proposed", "reason": "merge deep forest and forests", "tag": "activity/exploring_deep_forest"}]})
    client2 = ScriptedLLMClient([resp_b_mut])
    tracking_runner2 = CallTrackingStageRunner(
        llm=client2,
        cache=prompt_cache,
        artifact_writer=MagicMock(),
        structural_failure_tracker=MagicMock(),
        sleep_fn=lambda _: None,
    )

    res2 = resolve_tag_groups(
        groups=[group_a, group_b_mut],
        proposed_mappings=group_a_prop + group_b_prop_mut,
        current_tags=["activity/pottery_relaxing"],
        stage_runner=tracking_runner2,
        model_context_limit=65536,
        model_output_limit=32768,
    )

    # Provider called ONLY for mutated Group B; Group A hit cache!
    assert client2.call_count == 1
    assert len(tracking_runner2.recorded_calls) == 2
    assert tracking_runner2.recorded_calls[0].request_label == "pass_4_group_resolution_g1_of_2"
    assert tracking_runner2.recorded_calls[0].cached is True
    assert tracking_runner2.recorded_calls[1].request_label == "pass_4_group_resolution_g2_of_2"
    assert tracking_runner2.recorded_calls[1].cached is False

    # Both Group B cache paths now exist on disk
    assert group_b_cache_path_mut.exists()
    assert group_b_cache_path.exists()
    # Group A cache file remains 100% byte-identical
    assert group_a_cache_path.exists()
    assert group_a_cache_path.read_bytes() == group_a_cache_bytes_before

    # 3. Unrelated group insertion (Group C inserted before Group A): shifts Group A ordinal from 1 to 2
    group_c_prop = [
        {"candidate_id": "u4", "candidate_content": "hiking trail", "candidate_type": "fact", "category": "what", "tag": "activity/hiking_trail"},
    ]
    group_c_temp = TagResolutionGroup(
        group_key="",
        candidate_ids=("u4",),
        proposed_tags=("activity/hiking_trail",),
        existing_alternatives=(ExistingGroupAlternative(tag="activity/pottery_relaxing", matches=(ProposedExistingMatch(proposed_tag="activity/hiking_trail", score=6500, reasons=("same_root",)),)),),
        deterministic_outcome=None,
    )
    group_c_key = compute_group_key(group_c_temp, group_c_prop)
    group_c = TagResolutionGroup(
        group_key=group_c_key,
        candidate_ids=group_c_temp.candidate_ids,
        proposed_tags=group_c_temp.proposed_tags,
        existing_alternatives=group_c_temp.existing_alternatives,
        deterministic_outcome=None,
    )

    resp_c = json.dumps({"resolutions": [{"candidate_ids": ["u4"], "decision": "retain_proposed", "reason": "hiking trail is new", "tag": "activity/hiking_trail"}]})
    client3 = ScriptedLLMClient([resp_c])
    tracking_runner3 = CallTrackingStageRunner(
        llm=client3,
        cache=prompt_cache,
        artifact_writer=MagicMock(),
        structural_failure_tracker=MagicMock(),
        sleep_fn=lambda _: None,
    )

    res3 = resolve_tag_groups(
        groups=[group_c, group_a, group_b_mut],
        proposed_mappings=group_c_prop + group_a_prop + group_b_prop_mut,
        current_tags=["activity/pottery_relaxing"],
        stage_runner=tracking_runner3,
        model_context_limit=65536,
        model_output_limit=32768,
    )

    # Provider called ONLY for newly inserted Group C; Group A and mutated Group B both hit cache despite ordinal shift!
    assert client3.call_count == 1
    assert len(tracking_runner3.recorded_calls) == 3
    # Assert exact changed request labels proving ordinal shift from g1_of_2 to g2_of_3
    assert tracking_runner3.recorded_calls[0].request_label == "pass_4_group_resolution_g1_of_3"
    assert tracking_runner3.recorded_calls[0].cached is False
    assert tracking_runner3.recorded_calls[1].request_label == "pass_4_group_resolution_g2_of_3"
    assert tracking_runner3.recorded_calls[1].cached is True
    assert tracking_runner3.recorded_calls[2].request_label == "pass_4_group_resolution_g3_of_3"
    assert tracking_runner3.recorded_calls[2].cached is True

    # Group A key, prompt, path, and content remain completely stable and byte-identical
    assert prompt_cache.path_for(group_a_prompt, stage="pruning_group") == group_a_cache_path
    assert group_a_cache_path.read_bytes() == group_a_cache_bytes_before


def test_max_shape_context_and_output_boundaries(tmp_path: Path):
    """Contract 7: Capacity boundary — max-shape synthetic group reaches provider with calculated output allowance; 1 token below fails before provider and persistence."""
    # Build maximum-shape synthetic group: 64 candidates, 32 proposed tags, 32 existing alternatives
    prop_entries = []
    proposed_tags = [f"activity/action_{i}" for i in range(GROUP_MAX_PROPOSED_PATHS)]
    for i in range(GROUP_MAX_CANDIDATES):
        cid = f"u{i+1}"
        ptag = proposed_tags[i % len(proposed_tags)]
        prop_entries.append({
            "candidate_id": cid,
            "candidate_content": f"candidate content {i+1} for testing capacity boundary limits",
            "candidate_type": "fact",
            "category": "what",
            "tag": ptag,
        })

    existing_alts = tuple(
        ExistingGroupAlternative(
            tag=f"activity/action_existing_{i}",
            matches=tuple(
                ProposedExistingMatch(
                    proposed_tag=ptag,
                    score=8000,
                    reasons=("same_root", "token:action"),
                )
                for ptag in proposed_tags[:2]
            ),
        )
        for i in range(GROUP_MAX_EXISTING_PATHS)
    )

    temp_group = TagResolutionGroup(
        group_key="",
        candidate_ids=tuple(e["candidate_id"] for e in prop_entries),
        proposed_tags=tuple(proposed_tags),
        existing_alternatives=existing_alts,
        deterministic_outcome=None,
    )
    g_key = compute_group_key(temp_group, prop_entries)
    group = TagResolutionGroup(
        group_key=g_key,
        candidate_ids=temp_group.candidate_ids,
        proposed_tags=temp_group.proposed_tags,
        existing_alternatives=temp_group.existing_alternatives,
        deterministic_outcome=None,
    )

    req_output_tokens = calculate_group_output_budget(
        group=group,
        proposed_mappings=prop_entries,
    )
    prompt_text = format_group_resolution_prompt(group=group, proposed_mappings=prop_entries)
    prompt_utf8_bytes = len(prompt_text.encode("utf-8"))
    combined_requirement = prompt_utf8_bytes + req_output_tokens

    resp_valid = json.dumps({
        "resolutions": [
            {
                "candidate_ids": [f"u{i+1}", f"u{i+1+len(proposed_tags)}"],
                "decision": "retain_proposed",
                "reason": "candidates describe action category in group",
                "tag": proposed_tags[i],
            }
            for i in range(len(proposed_tags))
        ]
    })

    # 1. 65536 context limit and 32768 output limit succeed
    client1 = ScriptedLLMClient([resp_valid])
    writer1 = MagicMock()
    runner1 = IngestionStageRunner(
        llm=client1,
        cache=CasePromptCache(tmp_path / "cache1", provider="openai", model="gpt-4o", pipeline_version=FOUR_PASS_PIPELINE_VERSION, rendering_mode="speaker_caption"),
        artifact_writer=writer1,
        structural_failure_tracker=MagicMock(),
        sleep_fn=lambda _: None,
    )
    res1 = resolve_tag_groups(
        groups=[group],
        proposed_mappings=prop_entries,
        current_tags=[alt.tag for alt in existing_alts],
        stage_runner=runner1,
        model_context_limit=65536,
        model_output_limit=32768,
    )
    assert res1.cached is False
    assert client1.call_count == 1

    # 2. Output limit exactly equal to calculated output requirement succeeds
    client2 = ScriptedLLMClient([resp_valid])
    writer2 = MagicMock()
    runner2 = IngestionStageRunner(
        llm=client2,
        cache=CasePromptCache(tmp_path / "cache2", provider="openai", model="gpt-4o", pipeline_version=FOUR_PASS_PIPELINE_VERSION, rendering_mode="speaker_caption"),
        artifact_writer=writer2,
        structural_failure_tracker=MagicMock(),
        sleep_fn=lambda _: None,
    )
    res2 = resolve_tag_groups(
        groups=[group],
        proposed_mappings=prop_entries,
        current_tags=[alt.tag for alt in existing_alts],
        stage_runner=runner2,
        model_context_limit=65536,
        model_output_limit=req_output_tokens,
    )
    assert client2.call_count == 1

    # 3. Output limit 1 token below calculated requirement retains exact
    # proposed tags before any provider call; no impossible request or cache
    # write is made.
    cache_dir3 = tmp_path / "cache3"
    client3 = ScriptedLLMClient([RuntimeError("Provider MUST NOT be called when output limit is insufficient!")])
    writer3 = MagicMock()
    runner3 = IngestionStageRunner(
        llm=client3,
        cache=CasePromptCache(cache_dir3, provider="openai", model="gpt-4o", pipeline_version=FOUR_PASS_PIPELINE_VERSION, rendering_mode="speaker_caption"),
        artifact_writer=writer3,
        structural_failure_tracker=MagicMock(),
        sleep_fn=lambda _: None,
    )
    result3 = resolve_tag_groups(
        groups=[group],
        proposed_mappings=prop_entries,
        current_tags=[alt.tag for alt in existing_alts],
        stage_runner=runner3,
        model_context_limit=65536,
        model_output_limit=req_output_tokens - 1,
    )
    assert result3.cached is True
    assert client3.call_count == 0
    assert writer3.write_artifact.call_count == 0
    assert len(list(cache_dir3.glob("*.json"))) == 0, "Zero cache files MUST be written on capacity error"

    # 4. Context limit one token below the combined requirement follows the
    # same lossless fallback.
    cache_dir4 = tmp_path / "cache4"
    client4 = ScriptedLLMClient([RuntimeError("Provider MUST NOT be called when context limit is insufficient!")])
    writer4 = MagicMock()
    runner4 = IngestionStageRunner(
        llm=client4,
        cache=CasePromptCache(cache_dir4, provider="openai", model="gpt-4o", pipeline_version=FOUR_PASS_PIPELINE_VERSION, rendering_mode="speaker_caption"),
        artifact_writer=writer4,
        structural_failure_tracker=MagicMock(),
        sleep_fn=lambda _: None,
    )
    result4 = resolve_tag_groups(
        groups=[group],
        proposed_mappings=prop_entries,
        current_tags=[alt.tag for alt in existing_alts],
        stage_runner=runner4,
        model_context_limit=combined_requirement - 1,
        model_output_limit=req_output_tokens,
    )
    assert result4.cached is True
    assert client4.call_count == 0
    assert writer4.write_artifact.call_count == 0
    assert len(list(cache_dir4.glob("*.json"))) == 0, "Zero cache files MUST be written on capacity error"


def test_sidecar_orphan_and_committed_resume_matrix(tmp_path: Path):
    """Contract 8: Audit transaction recovery — sidecar failure prevents turn storage; orphan sidecar replacement and resume validation work as specified."""
    case = BenchmarkCase(
        benchmark="canonical_reuse_benchmark",
        case_id="case_audit_rec",
        display_name="Case Audit Rec",
        interactions=(
            BenchmarkInteraction(
                interaction_id="t1",
                source_id="s1",
                user_text="I love pottery class for relaxation.",
                assistant_text="",
                occurred_at=datetime(2026, 8, 20, 10, 0),
                note_date=date(2026, 8, 20),
            ),
        ),
    )

    resp_valid = [
        json.dumps({"concepts": [{"type": "fact", "category": "what", "content": "pottery class for relaxation", "evidence": "pottery class for relaxation"}]}),
        json.dumps({"mappings": [{"candidate_id": "u1", "category": "what", "tag": "activity/pottery_relaxing"}]}),
    ]

    # Subtest 1: Simulated sidecar write failure prevents remember_turn, leaves no note, leaves ontology unchanged
    dir_sub1 = tmp_path / "subtest_1"
    dir_sub1.mkdir(parents=True, exist_ok=True)
    prompt_cache1 = CasePromptCache(dir_sub1 / "cache", provider="openai", model="gpt-4o", pipeline_version=FOUR_PASS_PIPELINE_VERSION, rendering_mode="speaker_caption")
    client1 = ScriptedLLMClient(list(resp_valid))
    p_fac1, s_fac1 = _make_pipeline_and_store_factories(client1, prompt_cache1)
    runner1 = FourPassCaseRunner(pipeline_factory=p_fac1, store_factory=s_fac1, config=FourPassIngestionConfig(resume=True))

    with patch("src.methods.tag_graph.ingestion.runtime.write_decision_audit_atomic", side_effect=IOError("Disk write error")):
        with pytest.raises(IOError, match="Disk write error"):
            runner1.ingest_case(normalize_benchmark_case(case), output_dir=dir_sub1 / "case")

    assert len([f for f in (dir_sub1 / "case").glob("*.md") if f.name != "ontology.md"]) == 0, "Zero notes written on sidecar failure"
    assert len(FileTagGraphStore(dir_sub1 / "case").current_tags()) == 0, "Ontology must remain empty on sidecar write failure"

    # Subtest 2: Simulated remember_turn failure leaves an orphan sidecar; orphan sidecar is loaded and validated
    dir_sub2 = tmp_path / "subtest_2"
    dir_sub2.mkdir(parents=True, exist_ok=True)
    case_dir2 = dir_sub2 / "case"
    prompt_cache2 = CasePromptCache(dir_sub2 / "cache", provider="openai", model="gpt-4o", pipeline_version=FOUR_PASS_PIPELINE_VERSION, rendering_mode="speaker_caption")
    client2 = ScriptedLLMClient(list(resp_valid))
    p_fac2, s_fac2 = _make_pipeline_and_store_factories(client2, prompt_cache2)
    runner2 = FourPassCaseRunner(pipeline_factory=p_fac2, store_factory=s_fac2, config=FourPassIngestionConfig(resume=True))

    with patch.object(FileTagGraphStore, "remember_turn", side_effect=RuntimeError("Note write crashed")):
        with pytest.raises(RuntimeError, match="Note write crashed"):
            runner2.ingest_case(normalize_benchmark_case(case), output_dir=case_dir2)

    assert len([f for f in case_dir2.glob("*.md") if f.name != "ontology.md"]) == 0
    orphan_audits = list((case_dir2 / ".ingestion_audit").glob("*.json"))
    assert len(orphan_audits) == 1
    # Validate orphan sidecar schema and content
    loaded_orphan = load_decision_audit(
        orphan_audits[0],
        expected_benchmark=case.benchmark,
        expected_case_id=case.case_id,
        expected_interaction_id=case.interactions[0].interaction_id,
        expected_note_prefix=format_note_prefix(case.interactions[0].note_date, 1),
    )
    assert loaded_orphan["interaction_id"] == "t1"

    # Subtest 3: Retry on that same directory replaces orphan sidecar with valid committed audit
    client3 = ScriptedLLMClient(list(resp_valid))
    p_fac3, s_fac3 = _make_pipeline_and_store_factories(client3, prompt_cache2)
    runner3 = FourPassCaseRunner(pipeline_factory=p_fac3, store_factory=s_fac3, config=FourPassIngestionConfig(resume=True))

    res3 = runner3.ingest_case(normalize_benchmark_case(case), output_dir=case_dir2)
    assert res3.processed_count == 1
    assert len([f for f in case_dir2.glob("*.md") if f.name != "ontology.md"]) == 1
    assert len(list((case_dir2 / ".ingestion_audit").glob("*.json"))) == 1
    loaded_committed = load_decision_audit(
        orphan_audits[0],
        expected_benchmark=case.benchmark,
        expected_case_id=case.case_id,
        expected_interaction_id=case.interactions[0].interaction_id,
        expected_note_prefix=format_note_prefix(case.interactions[0].note_date, 1),
    )
    assert loaded_committed["interaction_id"] == "t1"

    # Subtest 4: Committed note with missing sidecar fails validate_sidecars_for_resume with exact DecisionAuditError
    dir_sub4 = tmp_path / "subtest_4"
    dir_sub4.mkdir(parents=True, exist_ok=True)
    case_dir4 = dir_sub4 / "case"
    prompt_cache4 = CasePromptCache(dir_sub4 / "cache", provider="openai", model="gpt-4o", pipeline_version=FOUR_PASS_PIPELINE_VERSION, rendering_mode="speaker_caption")
    client4 = ScriptedLLMClient(list(resp_valid))
    p_fac4, s_fac4 = _make_pipeline_and_store_factories(client4, prompt_cache4)
    runner4 = FourPassCaseRunner(pipeline_factory=p_fac4, store_factory=s_fac4, config=FourPassIngestionConfig(resume=True))
    runner4.ingest_case(normalize_benchmark_case(case), output_dir=case_dir4)

    # Delete sidecars
    for f in (case_dir4 / ".ingestion_audit").glob("*.json"):
        f.unlink()

    normalized_case = normalize_benchmark_case(case, artifact_name="case")
    with pytest.raises(
        DecisionAuditError,
        match=r"note_without_decision_audit:interaction=1",
    ):
        validate_sidecars_for_resume(cases=[normalized_case], base_out_dir=dir_sub4)

    # Subtest 5: Committed note with mismatched sidecar fails validate_sidecars_for_resume with exact DecisionAuditError
    dir_sub5 = tmp_path / "subtest_5"
    dir_sub5.mkdir(parents=True, exist_ok=True)
    case_dir5 = dir_sub5 / "case"
    prompt_cache5 = CasePromptCache(dir_sub5 / "cache", provider="openai", model="gpt-4o", pipeline_version=FOUR_PASS_PIPELINE_VERSION, rendering_mode="speaker_caption")
    client5 = ScriptedLLMClient(list(resp_valid))
    p_fac5, s_fac5 = _make_pipeline_and_store_factories(client5, prompt_cache5)
    runner5 = FourPassCaseRunner(pipeline_factory=p_fac5, store_factory=s_fac5, config=FourPassIngestionConfig(resume=True))
    runner5.ingest_case(normalize_benchmark_case(case), output_dir=case_dir5)

    # Overwrite sidecar with mismatched case_id
    mismatched_audit = build_decision_audit(
        benchmark=case.benchmark,
        case_id="mismatched_wrong_case_id",
        interaction_id=case.interactions[0].interaction_id,
        note_prefix=format_note_prefix(case.interactions[0].note_date, 1),
        memory_worthy=True,
        stage_status={"user_concepts": "LIVE", "assistant_concepts": "skip", "mapping": "LIVE", "pruning": "LIVE"},
        metrics={
            "mapping": {"discarded": 0, "proposed": 1, "retained": 1, "expected_candidates": 1, "lost_candidates": 0, "lost_candidate_ids": []},
            "pruning": {
                "created_new": 1,
                "deterministic_groups": 1,
                "discarded": 0,
                "final_tags": 1,
                "merged": 0,
                "model_resolved_groups": 0,
                "proposed": 1,
                "proposed_tags": 1,
                "resolution_decisions": [{
                    "candidate_ids": ["u1"],
                    "existing_alternatives": [],
                    "final_tag": "activity/pottery_relaxing",
                    "group_key": "a" * 64,
                    "model_checked": False,
                    "outcome": "isolated_new",
                    "proposed_tags": ["activity/pottery_relaxing"],
                    "reason": "deterministic isolated proposed tag",
                }],
                "resolution_groups": 1,
                "retained": 1,
                "reused_existing": 0,
            },
        },
    )
    sidecar_target = decision_audit_path(case_dir5, case.interactions[0].interaction_id)
    sidecar_target.write_text(json.dumps(mismatched_audit), encoding="utf-8")

    with pytest.raises(DecisionAuditError, match=r"(?i)case.*mismatch"):
        validate_sidecars_for_resume(cases=[normalized_case], base_out_dir=dir_sub5)

    # Subtest 6: Duplicate matching note fails validate_sidecars_for_resume with exact DecisionAuditError
    dir_sub6 = tmp_path / "subtest_6"
    dir_sub6.mkdir(parents=True, exist_ok=True)
    case_dir6 = dir_sub6 / "case"
    prompt_cache6 = CasePromptCache(dir_sub6 / "cache", provider="openai", model="gpt-4o", pipeline_version=FOUR_PASS_PIPELINE_VERSION, rendering_mode="speaker_caption")
    client6 = ScriptedLLMClient(list(resp_valid))
    p_fac6, s_fac6 = _make_pipeline_and_store_factories(client6, prompt_cache6)
    runner6 = FourPassCaseRunner(pipeline_factory=p_fac6, store_factory=s_fac6, config=FourPassIngestionConfig(resume=True))
    runner6.ingest_case(normalize_benchmark_case(case), output_dir=case_dir6)

    # Create a duplicate note matching the same prefix
    note_p = [f for f in case_dir6.glob("*.md") if f.name != "ontology.md"][0]
    dup_note = case_dir6 / f"{note_p.stem}_dup.md"
    dup_note.write_text(note_p.read_text(encoding="utf-8"), encoding="utf-8")

    with pytest.raises(
        DecisionAuditError,
        match=r"multiple_notes:interaction=1",
    ):
        validate_sidecars_for_resume(cases=[normalized_case], base_out_dir=dir_sub6)


def test_system_fixture_emits_no_source_text_or_internal_fingerprint_publicly(tmp_path: Path):
    """Contract 9: Privacy and protected state — public artifacts omit group fingerprints; sidecars contain zero raw candidate or source text; pre-existing fixtures untouched."""
    case = _make_sample_case()
    case_dir = tmp_path / "case_dir"
    cache_dir = tmp_path / "cache"
    case_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)

    # Snapshot all file types across pre-existing protected fixtures in the codebase (excluding canonical_reuse_group_resolution)
    locomo_fixture_dir = Path(__file__).resolve().parent.parent.parent / "fixtures/benchmarks"
    pre_existing_snapshots = {}
    for p in locomo_fixture_dir.rglob("*"):
        if p.is_file() and "canonical_reuse_group_resolution" not in str(p):
            pre_existing_snapshots[str(p)] = p.read_bytes()

    prompt_cache = CasePromptCache(
        cache_dir,
        provider="openai",
        model="gpt-4o",
        pipeline_version=FOUR_PASS_PIPELINE_VERSION,
        rendering_mode="speaker_caption",
    )

    responses = _make_scripted_responses_7_turns()
    client = ScriptedLLMClient(responses)

    pipeline_factory, store_factory = _make_pipeline_and_store_factories(client, prompt_cache)
    runner = FourPassCaseRunner(
        pipeline_factory=pipeline_factory,
        store_factory=store_factory,
        config=FourPassIngestionConfig(resume=True),
    )

    runner.ingest_case(normalize_benchmark_case(case), output_dir=case_dir)

    # 1. Inspect all sidecar files against ALL interactions' text and candidate content
    sidecar_files = list((case_dir / ".ingestion_audit").glob("*.json"))
    assert len(sidecar_files) == 7

    all_user_texts = [interaction.user_text for interaction in case.interactions]

    # Derive candidate concept content and evidence strings from all scripted extraction responses unconditionally
    derived_candidate_contents = set()
    for resp_str in responses:
        parsed_resp = json.loads(resp_str)
        if "concepts" in parsed_resp:
            for c in parsed_resp["concepts"]:
                if "content" in c and c["content"]:
                    derived_candidate_contents.add(c["content"])
                if "evidence" in c and c["evidence"]:
                    derived_candidate_contents.add(c["evidence"])

    multi_token_candidate_contents = {c for c in derived_candidate_contents if " " in c}
    assert len(multi_token_candidate_contents) >= 6

    actual_group_keys = set()
    for sidecar_p in sidecar_files:
        sidecar_text = sidecar_p.read_text(encoding="utf-8")
        audit_dict = json.loads(sidecar_text)

        # Check every interaction full text string against every sidecar unconditionally
        for utext in all_user_texts:
            assert utext not in sidecar_text, f"User text {utext!r} leaked into sidecar {sidecar_p.name}"

        # Check every multi-token candidate extraction phrase against every sidecar unconditionally
        for ctext in multi_token_candidate_contents:
            assert ctext not in sidecar_text, f"Candidate text {ctext!r} leaked into sidecar {sidecar_p.name}"

        # Recursive check to ensure forbidden fields and candidate object dictionaries do not appear anywhere in the JSON tree
        def _check_forbidden_keys_and_values(node: Any):
            if isinstance(node, dict):
                for k, v in node.items():
                    assert k not in {"user_text", "assistant_text", "candidate_content", "candidate_type", "evidence"}, f"Forbidden key {k} found in sidecar"
                    _check_forbidden_keys_and_values(v)
            elif isinstance(node, list):
                for item in node:
                    _check_forbidden_keys_and_values(item)

        _check_forbidden_keys_and_values(audit_dict)

        # Collect group keys
        for dec in audit_dict.get("metrics", {}).get("pruning", {}).get("resolution_decisions", []):
            if "group_key" in dec and dec["group_key"]:
                actual_group_keys.add(dec["group_key"])

    # 2. Inspect all public note markdown files & ontology
    assert len(actual_group_keys) >= 4
    note_files = [f for f in case_dir.glob("*.md") if f.name != "ontology.md"]
    assert len(note_files) == 7

    for note_file in note_files:
        note_text = note_file.read_text(encoding="utf-8")
        assert ".ingestion_audit" not in note_text
        for gkey in actual_group_keys:
            assert gkey not in note_text, f"Internal group_key {gkey} leaked into public note {note_file.name}"

    ont_text = (case_dir / "ontology.md").read_text(encoding="utf-8")
    for gkey in actual_group_keys:
        assert gkey not in ont_text, f"Internal group_key {gkey} leaked into ontology.md"

    # 3. Prove protected pre-existing repository fixture files (all file types) are completely untouched
    assert len(pre_existing_snapshots) > 0
    for p_str, expected_bytes in pre_existing_snapshots.items():
        assert Path(p_str).read_bytes() == expected_bytes, f"Protected historical fixture {p_str} was mutated!"
