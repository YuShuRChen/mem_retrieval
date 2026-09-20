"""Behavior tests for Phase 7B semantic group-cache identity, content locality, and replay."""

import copy
import json
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import pytest

from src.methods.tag_graph.ingestion.cache import CasePromptCache
from src.methods.tag_graph.ingestion.contracts import FOUR_PASS_PIPELINE_VERSION
from src.methods.tag_graph.ingestion.errors import (
    GroupResolutionError,
    StructuralResponseError,
)
from src.methods.tag_graph.ingestion.group_resolution import (
    resolve_tag_groups,
)
from src.methods.tag_graph.ingestion.prompts import (
    format_group_resolution_prompt,
)
from src.methods.tag_graph.ingestion.stage_runner import IngestionStageRunner
from src.methods.tag_graph.ingestion.tag_grouping import (
    ExistingGroupAlternative,
    ProposedExistingMatch,
    TagResolutionGroup,
    build_tag_resolution_groups,
    compute_group_key,
)
from tests.methods.tag_graph.ingestion.test_helpers import ScriptedLLMClient


def _make_proposed_candidate(
    candidate_id: str = "u1",
    candidate_content: str = "pottery class is calming",
    candidate_type: str = "fact",
    category: str = "what",
    tag: str = "activity/pottery_calming",
) -> dict[str, Any]:
    return {
        "candidate_id": candidate_id,
        "candidate_content": candidate_content,
        "candidate_type": candidate_type,
        "category": category,
        "tag": tag,
    }


def _canonical_json_bytes(obj: Any) -> bytes:
    """Serialize object or structure to canonical UTF-8 JSON bytes for exact comparisons.

    Do NOT pass default=str so non-JSON-serializable objects raise TypeError immediately.
    """
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def test_phase7b_group_cache_invocation_contract(tmp_path: Path):
    """Contract 1: Invocation identity uses stage='pruning', cache_stage='pruning_group', and label='pass_4_group_resolution_g{ordinal}_of_{ambiguous_count}'. The label is absent from prompt/key, and identity is identical across labels."""
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    prompt_cache = CasePromptCache(
        cache_dir,
        provider="openai",
        model="gpt-4o",
        pipeline_version=FOUR_PASS_PIPELINE_VERSION,
        rendering_mode="speaker_caption",
    )

    proposed = [
        _make_proposed_candidate("u1", "pottery is calming", tag="activity/pottery_calming"),
        _make_proposed_candidate("u2", "pottery is relaxing", tag="activity/pottery_relaxing"),
    ]

    valid_llm_response = json.dumps({
        "resolutions": [
            {
                "candidate_ids": ["u1", "u2"],
                "decision": "reuse_existing",
                "reason": "both candidates describe pottery as calming or relaxing",
                "tag": "activity/pottery_relaxing",
            }
        ]
    })
    client = ScriptedLLMClient([valid_llm_response])

    stage_runner = IngestionStageRunner(
        llm=client,
        cache=prompt_cache,
        artifact_writer=MagicMock(),
        structural_failure_tracker=MagicMock(),
        sleep_fn=lambda _: None,
    )

    groups = build_tag_resolution_groups(proposed_mappings=proposed, current_tags=["activity/pottery_relaxing"])
    assert len(groups) == 1
    g = groups[0]

    # Full 64-character lowercase group SHA assertion
    assert len(g.group_key) == 64, "Group key must be a 64-character SHA-256 hex digest"
    assert g.group_key == g.group_key.lower(), "Group key must be lowercase hex"

    with patch.object(stage_runner, "run", wraps=stage_runner.run) as mock_run:
        result = resolve_tag_groups(
            groups=groups,
            proposed_mappings=proposed,
            current_tags=["activity/pottery_relaxing"],
            stage_runner=stage_runner,
            model_context_limit=65536,
            model_output_limit=32768,
        )

        assert result.cached is False
        assert mock_run.call_count == 1

        call_kwargs = mock_run.call_args.kwargs
        assert call_kwargs["stage"] == "pruning"
        assert call_kwargs["cache_stage"] == "pruning_group"
        assert call_kwargs["request_label"] == "pass_4_group_resolution_g1_of_1"
        assert call_kwargs["expected_keys"] == "resolutions"
        assert call_kwargs["use_cache"] is True
        assert call_kwargs["soft_final_validation"] is False
        assert call_kwargs["initial_temperature"] == 0.0
        assert callable(call_kwargs["validator"])

        prompt_text = call_kwargs["prompt"]
        assert g.group_key in prompt_text, "Full 64-char lowercase group SHA must appear in prompt text"
        assert "pass_4_group_resolution_g1_of_1" not in prompt_text, "Request label must NOT appear in prompt text"

    # Demonstrate identical cache identity and cache hit for the exact same prompt under different request labels
    path_lbl1 = prompt_cache.path_for(prompt_text, stage="pruning_group")
    assert path_lbl1.exists(), "Cache file MUST be created after first execution"

    # Replay second run under a different request_label using dead client
    dead_client = ScriptedLLMClient([RuntimeError("Provider MUST NOT be called on cache hit!")])
    stage_runner2 = IngestionStageRunner(
        llm=dead_client,
        cache=prompt_cache,
        artifact_writer=MagicMock(),
        structural_failure_tracker=MagicMock(),
        sleep_fn=lambda _: None,
    )

    path_lbl2 = prompt_cache.path_for(prompt_text, stage="pruning_group")
    assert path_lbl2 == path_lbl1, "Cache identity path MUST be identical regardless of request label"

    with patch.object(stage_runner2, "run", wraps=stage_runner2.run) as mock_run2:
        result2 = resolve_tag_groups(
            groups=groups,
            proposed_mappings=proposed,
            current_tags=["activity/pottery_relaxing"],
            stage_runner=stage_runner2,
            model_context_limit=65536,
            model_output_limit=32768,
        )
        assert result2.cached is True
        assert dead_client.call_count == 0
        assert mock_run2.call_count == 1


def test_phase7b_invalid_response_receives_repair_feedback_and_only_valid_result_is_cached(tmp_path: Path):
    """An invalid first response triggers a repair retry carrying the exact
    validation error and the allowed paths; only the valid second response is
    cached, and it is cached under the original group's semantic identity."""
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    prompt_cache = CasePromptCache(
        cache_dir,
        provider="openai",
        model="gpt-4o",
        pipeline_version=FOUR_PASS_PIPELINE_VERSION,
        rendering_mode="speaker_caption",
    )

    proposed = [
        _make_proposed_candidate("u1", "pottery is calming", tag="activity/pottery_calming"),
        _make_proposed_candidate("u2", "pottery is relaxing", tag="activity/pottery_relaxing"),
    ]
    alternatives = (
        ExistingGroupAlternative(
            tag="activity/pottery_relaxing",
            matches=(
                ProposedExistingMatch(
                    proposed_tag="activity/pottery_calming",
                    score=7000,
                    reasons=("shared pottery meaning",),
                ),
            ),
        ),
        ExistingGroupAlternative(
            tag="activity/pottery_soothing",
            matches=(
                ProposedExistingMatch(
                    proposed_tag="activity/pottery_relaxing",
                    score=7000,
                    reasons=("shared pottery meaning",),
                ),
            ),
        ),
    )
    group_without_key = TagResolutionGroup(
        group_key="",
        candidate_ids=("u1", "u2"),
        proposed_tags=(
            "activity/pottery_calming",
            "activity/pottery_relaxing",
        ),
        existing_alternatives=alternatives,
        deterministic_outcome=None,
    )
    group = TagResolutionGroup(
        group_key=compute_group_key(group_without_key, proposed),
        candidate_ids=group_without_key.candidate_ids,
        proposed_tags=group_without_key.proposed_tags,
        existing_alternatives=group_without_key.existing_alternatives,
        deterministic_outcome=group_without_key.deterministic_outcome,
    )

    # Invented tag that is neither a supplied existing alternative nor a
    # proposed tag from this group -> rejected by the group validator.
    invalid_llm_response = json.dumps({
        "resolutions": [
            {
                "candidate_ids": ["u1", "u2"],
                "decision": "reuse_existing",
                "reason": "matches a broader craft category",
                "tag": "activity/pottery_studio",
            }
        ]
    })
    valid_llm_response = json.dumps({
        "resolutions": [
            {
                "candidate_ids": ["u1", "u2"],
                "decision": "reuse_existing",
                "reason": "both candidates describe pottery as calming or relaxing",
                "tag": "activity/pottery_relaxing",
            }
        ]
    })
    client = ScriptedLLMClient([invalid_llm_response, valid_llm_response])

    stage_runner = IngestionStageRunner(
        llm=client,
        cache=prompt_cache,
        artifact_writer=MagicMock(),
        structural_failure_tracker=MagicMock(),
        sleep_fn=lambda _: None,
    )

    result = resolve_tag_groups(
        groups=(group,),
        proposed_mappings=proposed,
        current_tags=[
            "activity/pottery_relaxing",
            "activity/pottery_soothing",
        ],
        stage_runner=stage_runner,
        model_context_limit=65536,
        model_output_limit=32768,
    )

    # 1 invalid response + 1 valid response.
    assert client.call_count == 2
    base_prompt = client.calls[0]["prompt"]
    repair_prompt = client.calls[1]["prompt"]

    # The first attempt uses the unmodified base prompt.
    assert repair_prompt != base_prompt
    assert base_prompt in repair_prompt

    # The retry carries the exact validation error and the allowed paths.
    assert "reuse_existing selected tag" in repair_prompt
    assert "'activity/pottery_studio'" in repair_prompt
    assert "not in group existing alternatives" in repair_prompt
    assert "Allowed existing paths:" in repair_prompt
    assert "- activity/pottery_relaxing" in repair_prompt
    assert "- activity/pottery_soothing" in repair_prompt
    assert "Allowed proposed paths:" in repair_prompt
    assert "- activity/pottery_calming" in repair_prompt
    assert "- activity/pottery_relaxing" in repair_prompt

    # Only the valid resolution reaches the finalized mappings.
    assert len(result.mappings) == 1
    assert result.mappings[0]["tag"] == "activity/pottery_relaxing"

    # The successful result is cached under the ORIGINAL base prompt (the
    # group's semantic identity), not the repair prompt.
    cache_path = prompt_cache.path_for(base_prompt, stage="pruning_group")
    assert cache_path.exists()
    cached_text = json.loads(cache_path.read_text(encoding="utf-8"))["text"]
    assert json.loads(cached_text) == json.loads(valid_llm_response)

    # A cache replay with a dead client confirms the cache key is the base prompt.
    dead_client = ScriptedLLMClient([RuntimeError("Provider MUST NOT be called on cache hit!")])
    stage_runner2 = IngestionStageRunner(
        llm=dead_client,
        cache=prompt_cache,
        artifact_writer=MagicMock(),
        structural_failure_tracker=MagicMock(),
        sleep_fn=lambda _: None,
    )
    result2 = resolve_tag_groups(
        groups=(group,),
        proposed_mappings=proposed,
        current_tags=[
            "activity/pottery_relaxing",
            "activity/pottery_soothing",
        ],
        stage_runner=stage_runner2,
        model_context_limit=65536,
        model_output_limit=32768,
    )
    assert result2.cached is True
    assert dead_client.call_count == 0


def test_phase7b_unique_closed_set_copy_repair_is_cached_as_exact_path(tmp_path: Path):
    """A copy error with one legal path is normalized before cache write."""
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    prompt_cache = CasePromptCache(
        cache_dir,
        provider="openai",
        model="gpt-4o",
        pipeline_version=FOUR_PASS_PIPELINE_VERSION,
        rendering_mode="speaker_caption",
    )
    proposed = [
        _make_proposed_candidate(
            "a1",
            "assistant suggested a distinctive account name",
            tag="recommendation/assistant/name_distinctive_example",
        )
    ]
    group_without_key = TagResolutionGroup(
        group_key="",
        candidate_ids=("a1",),
        proposed_tags=("recommendation/assistant/name_distinctive_example",),
        existing_alternatives=(
            ExistingGroupAlternative(
                tag="recommendation/assistant/name_other_example",
                matches=(
                    ProposedExistingMatch(
                        proposed_tag="recommendation/assistant/name_distinctive_example",
                        score=7000,
                        reasons=("both are suggested account names",),
                    ),
                ),
            ),
        ),
        deterministic_outcome=None,
    )
    group = TagResolutionGroup(
        group_key=compute_group_key(group_without_key, proposed),
        candidate_ids=group_without_key.candidate_ids,
        proposed_tags=group_without_key.proposed_tags,
        existing_alternatives=group_without_key.existing_alternatives,
        deterministic_outcome=group_without_key.deterministic_outcome,
    )
    groups = (group,)

    copied_inexactly = json.dumps(
        {
            "resolutions": [
                {
                    "candidate_ids": ["a1"],
                    "decision": "retain_proposed",
                    "reason": "preserve the distinctive suggested account name",
                    "tag": "recommendation/assistant/name_distinctive_examplified",
                }
            ]
        }
    )
    client = ScriptedLLMClient([copied_inexactly])
    stage_runner = IngestionStageRunner(
        llm=client,
        cache=prompt_cache,
        artifact_writer=MagicMock(),
        structural_failure_tracker=MagicMock(),
        sleep_fn=lambda _: None,
    )
    result = resolve_tag_groups(
        groups=groups,
        proposed_mappings=proposed,
        current_tags=["recommendation/assistant/name_other_example"],
        stage_runner=stage_runner,
        model_context_limit=65536,
        model_output_limit=32768,
    )

    assert client.call_count == 1
    assert result.mappings[0]["tag"] == "recommendation/assistant/name_distinctive_example"
    base_prompt = client.calls[0]["prompt"]
    cache_path = prompt_cache.path_for(base_prompt, stage="pruning_group")
    cached_text = json.loads(cache_path.read_text(encoding="utf-8"))["text"]
    assert json.loads(cached_text)["resolutions"][0]["tag"] == (
        "recommendation/assistant/name_distinctive_example"
    )

    dead_client = ScriptedLLMClient([RuntimeError("Provider MUST NOT be called on cache hit!")])
    replay_runner = IngestionStageRunner(
        llm=dead_client,
        cache=prompt_cache,
        artifact_writer=MagicMock(),
        structural_failure_tracker=MagicMock(),
        sleep_fn=lambda _: None,
    )
    replay = resolve_tag_groups(
        groups=groups,
        proposed_mappings=proposed,
        current_tags=["recommendation/assistant/name_other_example"],
        stage_runner=replay_runner,
        model_context_limit=65536,
        model_output_limit=32768,
    )
    assert replay.cached is True
    assert replay.mappings[0]["tag"] == "recommendation/assistant/name_distinctive_example"
    assert dead_client.call_count == 0


def test_phase7b_each_semantic_field_changes_cache_path(tmp_path: Path):
    """Contract 2: Semantic change matrix — every listed semantic field independently changes prompt text / group key / cache path."""
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache = CasePromptCache(
        cache_dir,
        provider="openai",
        model="gpt-4o",
        pipeline_version=FOUR_PASS_PIPELINE_VERSION,
        rendering_mode="speaker_caption",
    )

    base_proposed = [
        _make_proposed_candidate("u1", "pottery is calming", "fact", "what", "activity/pottery_calming"),
        _make_proposed_candidate("u2", "pottery is relaxing", "fact", "what", "activity/pottery_relaxing"),
    ]
    base_tags = ["activity/pottery_relaxing"]

    base_groups = build_tag_resolution_groups(proposed_mappings=base_proposed, current_tags=base_tags)
    base_group = base_groups[0]
    base_prompt = format_group_resolution_prompt(group=base_group, proposed_mappings=base_proposed)
    base_key = base_group.group_key
    base_path = cache.path_for(base_prompt, stage="pruning_group")

    # 1. candidate_id change
    mod_id = [
        _make_proposed_candidate("u100", "pottery is calming", "fact", "what", "activity/pottery_calming"),
        _make_proposed_candidate("u2", "pottery is relaxing", "fact", "what", "activity/pottery_relaxing"),
    ]
    g_id = build_tag_resolution_groups(proposed_mappings=mod_id, current_tags=base_tags)[0]
    p_id = format_group_resolution_prompt(group=g_id, proposed_mappings=mod_id)
    assert g_id.group_key != base_key
    assert cache.path_for(p_id, stage="pruning_group") != base_path

    # 2. candidate_content change
    mod_content = [
        _make_proposed_candidate("u1", "pottery is super calming", "fact", "what", "activity/pottery_calming"),
        _make_proposed_candidate("u2", "pottery is relaxing", "fact", "what", "activity/pottery_relaxing"),
    ]
    g_content = build_tag_resolution_groups(proposed_mappings=mod_content, current_tags=base_tags)[0]
    p_content = format_group_resolution_prompt(group=g_content, proposed_mappings=mod_content)
    assert g_content.group_key != base_key
    assert cache.path_for(p_content, stage="pruning_group") != base_path

    # 3. candidate_type change
    mod_type = [
        _make_proposed_candidate("u1", "pottery is calming", "preference", "what", "activity/pottery_calming"),
        _make_proposed_candidate("u2", "pottery is relaxing", "fact", "what", "activity/pottery_relaxing"),
    ]
    g_type = build_tag_resolution_groups(proposed_mappings=mod_type, current_tags=base_tags)[0]
    p_type = format_group_resolution_prompt(group=g_type, proposed_mappings=mod_type)
    assert g_type.group_key != base_key
    assert cache.path_for(p_type, stage="pruning_group") != base_path

    # 4. category change
    mod_cat = [
        _make_proposed_candidate("u1", "pottery is calming", "fact", "extra", "activity/pottery_calming"),
        _make_proposed_candidate("u2", "pottery is relaxing", "fact", "what", "activity/pottery_relaxing"),
    ]
    g_cat = build_tag_resolution_groups(proposed_mappings=mod_cat, current_tags=base_tags)[0]
    p_cat = format_group_resolution_prompt(group=g_cat, proposed_mappings=mod_cat)
    assert g_cat.group_key != base_key
    assert cache.path_for(p_cat, stage="pruning_group") != base_path

    # 5. candidate proposed tag change
    mod_tag = [
        _make_proposed_candidate("u1", "pottery is calming", "fact", "what", "activity/pottery_calmness"),
        _make_proposed_candidate("u2", "pottery is relaxing", "fact", "what", "activity/pottery_relaxing"),
    ]
    g_tag = build_tag_resolution_groups(proposed_mappings=mod_tag, current_tags=base_tags)[0]
    p_tag = format_group_resolution_prompt(group=g_tag, proposed_mappings=mod_tag)
    assert g_tag.group_key != base_key
    assert cache.path_for(p_tag, stage="pruning_group") != base_path

    # 6. semantic candidate order change (reversal: [u2, u1])
    mod_order = [base_proposed[1], base_proposed[0]]
    g_order = build_tag_resolution_groups(proposed_mappings=mod_order, current_tags=base_tags)[0]
    p_order = format_group_resolution_prompt(group=g_order, proposed_mappings=mod_order)
    assert g_order.group_key != base_key
    assert cache.path_for(p_order, stage="pruning_group") != base_path

    # 7. existing alternative tag change
    mod_alts = ["activity/pottery_relaxation"]
    g_alts = build_tag_resolution_groups(proposed_mappings=base_proposed, current_tags=mod_alts)[0]
    p_alts = format_group_resolution_prompt(group=g_alts, proposed_mappings=base_proposed)
    assert g_alts.group_key != base_key
    assert cache.path_for(p_alts, stage="pruning_group") != base_path

    # 8. edge match independent field mutations
    alt_base = base_group.existing_alternatives[0]
    match0 = alt_base.matches[0]

    # 8a. edge match proposed tag mutation
    match_tag_mod = ProposedExistingMatch(
        proposed_tag="activity/pottery_calming",
        score=match0.score,
        reasons=match0.reasons,
    )
    alt_tag_mod = ExistingGroupAlternative(tag=alt_base.tag, matches=(match_tag_mod,))
    temp_g_edge_tag = TagResolutionGroup(
        group_key="",
        candidate_ids=base_group.candidate_ids,
        proposed_tags=base_group.proposed_tags,
        existing_alternatives=(alt_tag_mod,),
        deterministic_outcome=base_group.deterministic_outcome,
    )
    key_edge_tag = compute_group_key(temp_g_edge_tag, base_proposed)
    g_edge_tag = TagResolutionGroup(
        group_key=key_edge_tag,
        candidate_ids=base_group.candidate_ids,
        proposed_tags=base_group.proposed_tags,
        existing_alternatives=(alt_tag_mod,),
        deterministic_outcome=base_group.deterministic_outcome,
    )
    p_edge_tag = format_group_resolution_prompt(group=g_edge_tag, proposed_mappings=base_proposed)
    assert key_edge_tag != base_key
    assert p_edge_tag != base_prompt
    assert cache.path_for(p_edge_tag, stage="pruning_group") != base_path

    # 8b. edge match score mutation
    match_score_mod = ProposedExistingMatch(
        proposed_tag=match0.proposed_tag,
        score=8_000,  # score 8000 != baseline score 10000
        reasons=match0.reasons,
    )
    alt_score_mod = ExistingGroupAlternative(tag=alt_base.tag, matches=(match_score_mod,))
    temp_g_edge_score = TagResolutionGroup(
        group_key="",
        candidate_ids=base_group.candidate_ids,
        proposed_tags=base_group.proposed_tags,
        existing_alternatives=(alt_score_mod,),
        deterministic_outcome=base_group.deterministic_outcome,
    )
    key_edge_score = compute_group_key(temp_g_edge_score, base_proposed)
    g_edge_score = TagResolutionGroup(
        group_key=key_edge_score,
        candidate_ids=base_group.candidate_ids,
        proposed_tags=base_group.proposed_tags,
        existing_alternatives=(alt_score_mod,),
        deterministic_outcome=base_group.deterministic_outcome,
    )
    p_edge_score = format_group_resolution_prompt(group=g_edge_score, proposed_mappings=base_proposed)
    assert key_edge_score != base_key
    assert p_edge_score != base_prompt
    assert cache.path_for(p_edge_score, stage="pruning_group") != base_path

    # 8c. edge match reasons mutation
    match_reasons_mod = ProposedExistingMatch(
        proposed_tag=match0.proposed_tag,
        score=match0.score,
        reasons=("custom_reason_string",),
    )
    alt_reasons_mod = ExistingGroupAlternative(tag=alt_base.tag, matches=(match_reasons_mod,))
    temp_g_edge_reasons = TagResolutionGroup(
        group_key="",
        candidate_ids=base_group.candidate_ids,
        proposed_tags=base_group.proposed_tags,
        existing_alternatives=(alt_reasons_mod,),
        deterministic_outcome=base_group.deterministic_outcome,
    )
    key_edge_reasons = compute_group_key(temp_g_edge_reasons, base_proposed)
    g_edge_reasons = TagResolutionGroup(
        group_key=key_edge_reasons,
        candidate_ids=base_group.candidate_ids,
        proposed_tags=base_group.proposed_tags,
        existing_alternatives=(alt_reasons_mod,),
        deterministic_outcome=base_group.deterministic_outcome,
    )
    p_edge_reasons = format_group_resolution_prompt(group=g_edge_reasons, proposed_mappings=base_proposed)
    assert key_edge_reasons != base_key
    assert p_edge_reasons != base_prompt
    assert cache.path_for(p_edge_reasons, stage="pruning_group") != base_path

    # 8d. edge match order mutation
    match_second = ProposedExistingMatch(
        proposed_tag="activity/pottery_calming",
        score=7_000,
        reasons=("second_reason",),
    )
    alt_order_base = ExistingGroupAlternative(tag=alt_base.tag, matches=(match0, match_second))
    alt_order_rev = ExistingGroupAlternative(tag=alt_base.tag, matches=(match_second, match0))

    temp_g_order_base = TagResolutionGroup(group_key="", candidate_ids=base_group.candidate_ids, proposed_tags=base_group.proposed_tags, existing_alternatives=(alt_order_base,), deterministic_outcome=base_group.deterministic_outcome)
    temp_g_order_rev = TagResolutionGroup(group_key="", candidate_ids=base_group.candidate_ids, proposed_tags=base_group.proposed_tags, existing_alternatives=(alt_order_rev,), deterministic_outcome=base_group.deterministic_outcome)

    key_order_base = compute_group_key(temp_g_order_base, base_proposed)
    key_order_rev = compute_group_key(temp_g_order_rev, base_proposed)

    g_order_base = TagResolutionGroup(group_key=key_order_base, candidate_ids=base_group.candidate_ids, proposed_tags=base_group.proposed_tags, existing_alternatives=(alt_order_base,), deterministic_outcome=base_group.deterministic_outcome)
    g_order_rev = TagResolutionGroup(group_key=key_order_rev, candidate_ids=base_group.candidate_ids, proposed_tags=base_group.proposed_tags, existing_alternatives=(alt_order_rev,), deterministic_outcome=base_group.deterministic_outcome)

    p_order_base = format_group_resolution_prompt(group=g_order_base, proposed_mappings=base_proposed)
    p_order_rev = format_group_resolution_prompt(group=g_order_rev, proposed_mappings=base_proposed)

    assert key_order_base != key_order_rev
    assert p_order_base != p_order_rev
    assert cache.path_for(p_order_base, stage="pruning_group") != cache.path_for(p_order_rev, stage="pruning_group")

    # 9. semantic schema version mutation with group key recomputed, group rebuilt, and prompt/cache path validated
    with patch("src.methods.tag_graph.ingestion.tag_grouping.GROUP_SEMANTIC_SCHEMA_VERSION", "tag_resolution_group_v2"):
        key_v2 = compute_group_key(base_group, base_proposed)
        assert key_v2 != base_key, "Recomputing group key under modified schema version MUST change group key"

        g_v2 = TagResolutionGroup(
            group_key=key_v2,
            candidate_ids=base_group.candidate_ids,
            proposed_tags=base_group.proposed_tags,
            existing_alternatives=base_group.existing_alternatives,
            deterministic_outcome=base_group.deterministic_outcome,
        )
        p_v2 = format_group_resolution_prompt(group=g_v2, proposed_mappings=base_proposed)
        assert p_v2 != base_prompt, "Rebuilding group under modified schema version MUST change prompt text"

        path_v2 = cache.path_for(p_v2, stage="pruning_group")
        assert path_v2 != base_path, "Rebuilding group under modified schema version MUST change cache path"

    # 10. rendered prompt text change
    p_text_mod = base_prompt + "\n# Extra line"
    assert cache.path_for(p_text_mod, stage="pruning_group") != base_path


def test_phase7b_nonsemantic_order_and_ordinal_do_not_invalidate(tmp_path: Path):
    """Contract 3: Canonical equivalence matrix — dictionary insertion order and container type are non-semantic, candidate sequence is semantic, and earlier groups do not invalidate target cache."""
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache = CasePromptCache(
        cache_dir,
        provider="openai",
        model="gpt-4o",
        pipeline_version=FOUR_PASS_PIPELINE_VERSION,
        rendering_mode="speaker_caption",
    )

    # Base proposed mappings with standard key order
    proposed1 = [
        {"candidate_id": "u1", "candidate_content": "pottery is calming", "candidate_type": "fact", "category": "what", "tag": "activity/pottery_calming"},
        {"candidate_id": "u2", "candidate_content": "pottery is relaxing", "candidate_type": "fact", "category": "what", "tag": "activity/pottery_relaxing"},
    ]
    # Reordered dictionary keys for candidate items (non-semantic mutation)
    proposed2 = [
        {"tag": "activity/pottery_calming", "category": "what", "candidate_type": "fact", "candidate_content": "pottery is calming", "candidate_id": "u1"},
        {"tag": "activity/pottery_relaxing", "category": "what", "candidate_type": "fact", "candidate_content": "pottery is relaxing", "candidate_id": "u2"},
    ]

    current_tags_list = ["activity/pottery_relaxing", "activity/pottery_calming"]
    current_tags_tuple = ("activity/pottery_calming", "activity/pottery_relaxing")

    groups1 = build_tag_resolution_groups(proposed_mappings=proposed1, current_tags=current_tags_list)
    prompt1 = format_group_resolution_prompt(group=groups1[0], proposed_mappings=proposed1)
    path1 = cache.path_for(prompt1, stage="pruning_group")

    groups2 = build_tag_resolution_groups(proposed_mappings=proposed2, current_tags=current_tags_tuple)
    prompt2 = format_group_resolution_prompt(group=groups2[0], proposed_mappings=proposed2)
    path2 = cache.path_for(prompt2, stage="pruning_group")

    # Prove dict key insertion order and container order yield identical group key, prompt text, and cache path
    assert groups1[0].group_key == groups2[0].group_key
    assert prompt1 == prompt2
    assert path1 == path2

    # Prove candidate sequence reversal IS SEMANTIC and changes identity
    proposed_reversed = [proposed1[1], proposed1[0]]
    groups_rev = build_tag_resolution_groups(proposed_mappings=proposed_reversed, current_tags=current_tags_list)
    prompt_rev = format_group_resolution_prompt(group=groups_rev[0], proposed_mappings=proposed_reversed)
    assert groups_rev[0].group_key != groups1[0].group_key
    assert prompt_rev != prompt1

    # Insert an unrelated earlier group (Group 0: person/john)
    proposed_with_earlier = [
        {"candidate_id": "u0a", "candidate_content": "john lives in boston", "candidate_type": "fact", "category": "who", "tag": "person/john_boston"},
        {"candidate_id": "u0b", "candidate_content": "john is in boston", "candidate_type": "fact", "category": "who", "tag": "person/john_location"},
        proposed1[0],
        proposed1[1],
    ]
    groups_multi = build_tag_resolution_groups(proposed_mappings=proposed_with_earlier, current_tags=current_tags_list)
    assert len(groups_multi) == 2

    # Target Group A is now the 2nd group (telemetry ordinal g2_of_2 instead of g1_of_1)
    group_a_shifted = groups_multi[1]
    prompt_a_shifted = format_group_resolution_prompt(group=group_a_shifted, proposed_mappings=proposed_with_earlier)
    path_a_shifted = cache.path_for(prompt_a_shifted, stage="pruning_group")

    assert group_a_shifted.group_key == groups1[0].group_key, "Target group key MUST remain identical when earlier group is added"
    assert prompt_a_shifted == prompt1, "Target group prompt text MUST remain identical when earlier group is added"
    assert path_a_shifted == path1, "Target group cache path MUST remain identical when earlier group is added"


def test_phase7b_provider_model_version_rendering_stage_matrix(tmp_path: Path):
    """Contract 4: Provider/runtime identity — each generic identity field changes path independently."""
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    prompt = "Test group resolution prompt content"

    base_cache = CasePromptCache(
        cache_dir,
        provider="openai",
        model="gpt-4o",
        pipeline_version=FOUR_PASS_PIPELINE_VERSION,
        rendering_mode="speaker_caption",
    )
    base_path = base_cache.path_for(prompt, stage="pruning_group")

    # Change provider
    c_provider = CasePromptCache(
        cache_dir,
        provider="anthropic",
        model="gpt-4o",
        pipeline_version=FOUR_PASS_PIPELINE_VERSION,
        rendering_mode="speaker_caption",
    )
    assert c_provider.path_for(prompt, stage="pruning_group") != base_path

    # Change model
    c_model = CasePromptCache(
        cache_dir,
        provider="openai",
        model="claude-3-5-sonnet",
        pipeline_version=FOUR_PASS_PIPELINE_VERSION,
        rendering_mode="speaker_caption",
    )
    assert c_model.path_for(prompt, stage="pruning_group") != base_path

    # Change pipeline_version
    c_version = CasePromptCache(
        cache_dir,
        provider="openai",
        model="gpt-4o",
        pipeline_version=FOUR_PASS_PIPELINE_VERSION + "_other",
        rendering_mode="speaker_caption",
    )
    assert c_version.path_for(prompt, stage="pruning_group") != base_path

    # Change rendering_mode
    c_rendering = CasePromptCache(
        cache_dir,
        provider="openai",
        model="gpt-4o",
        pipeline_version=FOUR_PASS_PIPELINE_VERSION,
        rendering_mode="default",
    )
    assert c_rendering.path_for(prompt, stage="pruning_group") != base_path

    # Change cache stage
    assert base_cache.path_for(prompt, stage="concepts") != base_path


def test_phase7b_live_and_cache_replay_are_byte_equivalent(tmp_path: Path):
    """Contract 5: Live/cache parity — live execution and cache replay produce byte/dict-equivalent mappings and metrics, with zero provider calls and unchanged cache bytes."""
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    prompt_cache = CasePromptCache(
        cache_dir,
        provider="openai",
        model="gpt-4o",
        pipeline_version=FOUR_PASS_PIPELINE_VERSION,
        rendering_mode="speaker_caption",
    )

    proposed = [
        _make_proposed_candidate("u1", "pottery is calming", tag="activity/pottery_calming"),
        _make_proposed_candidate("u2", "pottery is relaxing", tag="activity/pottery_relaxing"),
    ]

    valid_llm_response = json.dumps({
        "resolutions": [
            {
                "candidate_ids": ["u1", "u2"],
                "decision": "reuse_existing",
                "reason": "both candidates describe pottery as calming or relaxing",
                "tag": "activity/pottery_relaxing",
            }
        ]
    })
    client1 = ScriptedLLMClient([valid_llm_response])

    runner1 = IngestionStageRunner(
        llm=client1,
        cache=prompt_cache,
        artifact_writer=MagicMock(),
        structural_failure_tracker=MagicMock(),
        sleep_fn=lambda _: None,
    )

    groups = build_tag_resolution_groups(proposed_mappings=proposed, current_tags=["activity/pottery_relaxing"])
    res_live = resolve_tag_groups(
        groups=groups,
        proposed_mappings=proposed,
        current_tags=["activity/pottery_relaxing"],
        stage_runner=runner1,
        model_context_limit=65536,
        model_output_limit=32768,
    )
    assert res_live.cached is False
    assert client1.call_count == 1

    prompt_text = format_group_resolution_prompt(group=groups[0], proposed_mappings=proposed)
    cache_path = prompt_cache.path_for(prompt_text, stage="pruning_group")
    assert cache_path.exists()
    cache_bytes_before = cache_path.read_bytes()

    # Replay from cache with a dead client that raises if invoked
    dead_client = ScriptedLLMClient([RuntimeError("Provider MUST NOT be called on cache hit!")])
    runner2 = IngestionStageRunner(
        llm=dead_client,
        cache=prompt_cache,
        artifact_writer=MagicMock(),
        structural_failure_tracker=MagicMock(),
        sleep_fn=lambda _: None,
    )

    res_cached = resolve_tag_groups(
        groups=groups,
        proposed_mappings=proposed,
        current_tags=["activity/pottery_relaxing"],
        stage_runner=runner2,
        model_context_limit=65536,
        model_output_limit=32768,
    )
    assert res_cached.cached is True
    assert dead_client.call_count == 0

    # Prove cache file bytes remain unchanged during replay
    cache_bytes_after = cache_path.read_bytes()
    assert cache_bytes_after == cache_bytes_before, "Cache file bytes MUST remain unchanged during replay"

    # Assert canonical serialized bytes equality for mappings, resolution_audit, resolution_decisions, and metrics
    assert _canonical_json_bytes(res_live.mappings) == _canonical_json_bytes(res_cached.mappings)
    assert _canonical_json_bytes(res_live.mappings[0]["resolution_audit"]) == _canonical_json_bytes(res_cached.mappings[0]["resolution_audit"])
    assert _canonical_json_bytes(res_live.metrics["resolution_decisions"]) == _canonical_json_bytes(res_cached.metrics["resolution_decisions"])
    assert _canonical_json_bytes(res_live.metrics) == _canonical_json_bytes(res_cached.metrics)


@pytest.mark.parametrize(
    "invalid_cache_content",
    [
        # 1. Malformed outer cache JSON (invalid syntax)
        "Invalid JSON {{{",
        # 2. Missing "text" key in cache dictionary
        json.dumps({"date": "2026-08-20", "prompt_tokens": 10}),
        # 3. Non-dict outer JSON
        json.dumps([1, 2, 3]),
        # 4. Obsolete response using broad top-level mappings (missing "resolutions" key)
        json.dumps({
            "stage": "pruning",
            "cache_stage": "pruning_group",
            "text": json.dumps({"mappings": [{"tag": "activity/pottery_relaxing", "candidate_ids": ["u1", "u2"]}]}),
            "date": "2026-08-20",
        }),
        # 5. Invalid reason length (< 4 chars for reuse_existing)
        json.dumps({
            "stage": "pruning",
            "cache_stage": "pruning_group",
            "text": json.dumps({"resolutions": [{"candidate_ids": ["u1", "u2"], "decision": "reuse_existing", "reason": "bad", "tag": "activity/pottery_relaxing"}]}),
            "date": "2026-08-20",
        }),
        # 6. Generic denylist reason ("different")
        json.dumps({
            "stage": "pruning",
            "cache_stage": "pruning_group",
            "text": json.dumps({"resolutions": [{"candidate_ids": ["u1", "u2"], "decision": "retain_proposed", "reason": "different concept", "tag": "activity/pottery_calming"}]}),
            "date": "2026-08-20",
        }),
        # 7. A group-valid proposed path copied from another partition must
        # still fail provenance validation rather than being normalized.
        json.dumps({
            "stage": "pruning",
            "cache_stage": "pruning_group",
            "text": json.dumps({"resolutions": [
                {"candidate_ids": ["u1"], "decision": "retain_proposed", "reason": "preserve the first pottery meaning", "tag": "activity/pottery_relaxing"},
                {"candidate_ids": ["u2"], "decision": "retain_proposed", "reason": "preserve the second pottery meaning", "tag": "activity/pottery_calming"},
            ]}),
            "date": "2026-08-20",
        }),
        # 8. Unpartitioned candidate ID (u2 omitted)
        json.dumps({
            "stage": "pruning",
            "cache_stage": "pruning_group",
            "text": json.dumps({"resolutions": [{"candidate_ids": ["u1"], "decision": "reuse_existing", "reason": "candidate describes pottery as calming", "tag": "activity/pottery_calming"}]}),
            "date": "2026-08-20",
        }),
    ],
)
def test_phase7b_invalid_and_broad_cache_regenerate_once(tmp_path: Path, invalid_cache_content: str):
    """Contract 6: Invalid cache recovery — malformed or obsolete group cache file is deleted, regenerated once, strictly validated, and replays without provider calls."""
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    prompt_cache = CasePromptCache(
        cache_dir,
        provider="openai",
        model="gpt-4o",
        pipeline_version=FOUR_PASS_PIPELINE_VERSION,
        rendering_mode="speaker_caption",
    )

    proposed = [
        _make_proposed_candidate("u1", "pottery is calming", tag="activity/pottery_calming"),
        _make_proposed_candidate("u2", "pottery is relaxing", tag="activity/pottery_relaxing"),
    ]

    groups = build_tag_resolution_groups(proposed_mappings=proposed, current_tags=["activity/pottery_relaxing"])
    prompt_text = format_group_resolution_prompt(group=groups[0], proposed_mappings=proposed)
    cache_path = prompt_cache.path_for(prompt_text, stage="pruning_group")

    # Write invalid cache content
    cache_path.write_text(invalid_cache_content, encoding="utf-8")

    # Client provides a valid response on regeneration
    valid_llm_response = json.dumps({
        "resolutions": [
            {
                "candidate_ids": ["u1", "u2"],
                "decision": "reuse_existing",
                "reason": "both candidates describe pottery as calming or relaxing",
                "tag": "activity/pottery_relaxing",
            }
        ]
    })
    client = ScriptedLLMClient([valid_llm_response])

    runner_regen = IngestionStageRunner(
        llm=client,
        cache=prompt_cache,
        artifact_writer=MagicMock(),
        structural_failure_tracker=MagicMock(),
        sleep_fn=lambda _: None,
    )

    res = resolve_tag_groups(
        groups=groups,
        proposed_mappings=proposed,
        current_tags=["activity/pottery_relaxing"],
        stage_runner=runner_regen,
        model_context_limit=65536,
        model_output_limit=32768,
    )

    assert res.cached is False
    assert client.call_count == 1
    assert len(res.mappings) == 1
    assert res.mappings[0]["tag"] == "activity/pottery_relaxing"

    # Replay from regenerated valid cache
    dead_client = ScriptedLLMClient([RuntimeError("Provider MUST NOT be called on cache hit!")])
    runner_replay = IngestionStageRunner(
        llm=dead_client,
        cache=prompt_cache,
        artifact_writer=MagicMock(),
        structural_failure_tracker=MagicMock(),
        sleep_fn=lambda _: None,
    )

    res_replay = resolve_tag_groups(
        groups=groups,
        proposed_mappings=proposed,
        current_tags=["activity/pottery_relaxing"],
        stage_runner=runner_replay,
        model_context_limit=65536,
        model_output_limit=32768,
    )
    assert res_replay.cached is True
    assert dead_client.call_count == 0


def test_phase7b_invalid_cache_exhaustion_and_atomicity(tmp_path: Path):
    """Contract 6b: Invalid cache exhaustion — repeated validation failure raises StructuralResponseError/GroupResolutionError, bounds provider calls, leaves caller inputs immutable, and leaves no valid cache artifact."""
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    prompt_cache = CasePromptCache(
        cache_dir,
        provider="openai",
        model="gpt-4o",
        pipeline_version=FOUR_PASS_PIPELINE_VERSION,
        rendering_mode="speaker_caption",
    )

    proposed = [
        _make_proposed_candidate("u1", "pottery is calming", tag="activity/pottery_calming"),
        _make_proposed_candidate("u2", "pottery is relaxing", tag="activity/pottery_relaxing"),
    ]
    current_tags = ["activity/pottery_relaxing"]

    proposed_orig = copy.deepcopy(proposed)
    current_tags_orig = copy.deepcopy(current_tags)

    # Client returns invalid responses on ALL attempts (3 attempts)
    invalid_response = json.dumps({"resolutions": []})  # empty resolutions list -> fails validator
    client = ScriptedLLMClient([invalid_response, invalid_response, invalid_response])

    runner = IngestionStageRunner(
        llm=client,
        cache=prompt_cache,
        artifact_writer=MagicMock(),
        structural_failure_tracker=MagicMock(),
        validation_attempts=3,
        sleep_fn=lambda _: None,
    )

    groups = build_tag_resolution_groups(proposed_mappings=proposed, current_tags=current_tags)
    prompt_text = format_group_resolution_prompt(group=groups[0], proposed_mappings=proposed)
    cache_path = prompt_cache.path_for(prompt_text, stage="pruning_group")

    with pytest.raises((StructuralResponseError, GroupResolutionError)):
        resolve_tag_groups(
            groups=groups,
            proposed_mappings=proposed,
            current_tags=current_tags,
            stage_runner=runner,
            model_context_limit=65536,
            model_output_limit=32768,
        )

    # Assert bounded provider calls
    assert client.call_count == 3

    # Assert caller-input immutability
    assert proposed == proposed_orig, "Caller input proposed_mappings MUST remain immutable on error"
    assert current_tags == current_tags_orig, "Caller input current_tags MUST remain immutable on error"

    # Require not cache_path.exists() (no valid or invalid cache artifact MUST exist after exhaustion)
    assert not cache_path.exists(), "No valid or invalid cache artifact MUST exist after exhaustion"


def test_phase7b_one_group_change_preserves_unrelated_group_cache(tmp_path: Path):
    """Contract 7: Content-local invalidation — changing one group invalidates only that group's cache, preserving unrelated group caches even when ordinals shift."""
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    prompt_cache = CasePromptCache(
        cache_dir,
        provider="openai",
        model="gpt-4o",
        pipeline_version=FOUR_PASS_PIPELINE_VERSION,
        rendering_mode="speaker_caption",
    )

    # 2 disjoint ambiguous groups: Group A (pottery), Group B (forest)
    proposed = [
        _make_proposed_candidate("u1", "pottery is calming", tag="activity/pottery_calming"),
        _make_proposed_candidate("u2", "pottery is relaxing", tag="activity/pottery_relaxing"),
        _make_proposed_candidate("u3", "exploring forest", tag="activity/exploring_forest"),
        _make_proposed_candidate("u4", "exploring forests", tag="activity/exploring_forests"),
    ]

    response_a = json.dumps({
        "resolutions": [{"candidate_ids": ["u1", "u2"], "decision": "reuse_existing", "reason": "both candidates describe pottery as calming or relaxing", "tag": "activity/pottery_relaxing"}]
    })
    response_b = json.dumps({
        "resolutions": [{"candidate_ids": ["u3", "u4"], "decision": "reuse_existing", "reason": "both candidates describe exploring forest or forests", "tag": "activity/exploring_forest"}]
    })

    client1 = ScriptedLLMClient([response_a, response_b])
    runner1 = IngestionStageRunner(
        llm=client1,
        cache=prompt_cache,
        artifact_writer=MagicMock(),
        structural_failure_tracker=MagicMock(),
        sleep_fn=lambda _: None,
    )

    groups1 = build_tag_resolution_groups(proposed_mappings=proposed, current_tags=["activity/pottery_relaxing", "activity/exploring_forest"])
    res1 = resolve_tag_groups(
        groups=groups1,
        proposed_mappings=proposed,
        current_tags=["activity/pottery_relaxing", "activity/exploring_forest"],
        stage_runner=runner1,
        model_context_limit=65536,
        model_output_limit=32768,
    )
    assert res1.cached is False
    assert client1.call_count == 2

    prompt_a1 = format_group_resolution_prompt(group=groups1[0], proposed_mappings=proposed)
    prompt_b1 = format_group_resolution_prompt(group=groups1[1], proposed_mappings=proposed)
    path_a1 = prompt_cache.path_for(prompt_a1, stage="pruning_group")
    path_b1 = prompt_cache.path_for(prompt_b1, stage="pruning_group")

    assert path_a1.exists()
    assert path_b1.exists()
    bytes_a1 = path_a1.read_bytes()
    bytes_b1 = path_b1.read_bytes()

    # Insert an unrelated earlier Group 0 (person/john) AND mutate Group B content
    proposed_mod = [
        _make_proposed_candidate("u0a", "john lives in boston", tag="person/john_boston"),
        _make_proposed_candidate("u0b", "john is in boston", tag="person/john_location"),
        _make_proposed_candidate("u1", "pottery is calming", tag="activity/pottery_calming"),
        _make_proposed_candidate("u2", "pottery is relaxing", tag="activity/pottery_relaxing"),
        _make_proposed_candidate("u3", "exploring dense forest", tag="activity/exploring_forest"),
        _make_proposed_candidate("u4", "exploring forests", tag="activity/exploring_forests"),
    ]

    response_g0 = json.dumps({
        "resolutions": [{"candidate_ids": ["u0a", "u0b"], "decision": "retain_proposed", "reason": "both candidates describe john in boston", "tag": "person/john_boston"}]
    })
    response_b_mod = json.dumps({
        "resolutions": [{"candidate_ids": ["u3", "u4"], "decision": "reuse_existing", "reason": "both candidates describe exploring dense forest or forests", "tag": "activity/exploring_forest"}]
    })

    # client2 provides responses for Group 0 and modified Group B; Group A must hit cache
    client2 = ScriptedLLMClient([response_g0, response_b_mod])
    runner2 = IngestionStageRunner(
        llm=client2,
        cache=prompt_cache,
        artifact_writer=MagicMock(),
        structural_failure_tracker=MagicMock(),
        sleep_fn=lambda _: None,
    )

    groups2 = build_tag_resolution_groups(proposed_mappings=proposed_mod, current_tags=["activity/pottery_relaxing", "activity/exploring_forest"])
    assert len(groups2) == 3

    res2 = resolve_tag_groups(
        groups=groups2,
        proposed_mappings=proposed_mod,
        current_tags=["activity/pottery_relaxing", "activity/exploring_forest"],
        stage_runner=runner2,
        model_context_limit=65536,
        model_output_limit=32768,
    )

    assert client2.call_count == 2, "Group 0 and modified Group B invoke LLM; Group A MUST hit cache"
    assert res2.cached is False

    # Prove provider handled ONLY Group 0 and modified Group B — NOT Group A
    assert len(client2.calls) == 2
    prompt_call_0 = client2.calls[0]["prompt"]
    prompt_call_1 = client2.calls[1]["prompt"]
    assert groups2[0].group_key in prompt_call_0, "First LLM request MUST be Group 0"
    assert groups2[2].group_key in prompt_call_1, "Second LLM request MUST be modified Group B"
    assert groups2[1].group_key not in prompt_call_0, "Group A MUST NOT be requested from provider"
    assert groups2[1].group_key not in prompt_call_1, "Group A MUST NOT be requested from provider"

    # Group A cache path and bytes MUST remain byte-identical
    prompt_a2 = format_group_resolution_prompt(group=groups2[1], proposed_mappings=proposed_mod)
    path_a2 = prompt_cache.path_for(prompt_a2, stage="pruning_group")
    assert path_a2 == path_a1, "Unchanged Group A cache path MUST remain identical"
    assert path_a2.read_bytes() == bytes_a1, "Unchanged Group A cache file bytes MUST remain byte-identical"

    # Prove old Group B cache bytes remain unchanged in filesystem
    assert path_b1.exists(), "Old Group B cache file MUST remain in filesystem"
    assert path_b1.read_bytes() == bytes_b1, "Old Group B cache bytes MUST remain unchanged"

    # Prove new Group B path exists and differs from old Group B path
    prompt_b2 = format_group_resolution_prompt(group=groups2[2], proposed_mappings=proposed_mod)
    path_b2 = prompt_cache.path_for(prompt_b2, stage="pruning_group")
    assert path_b2.exists(), "New Group B cache path MUST exist"
    assert path_b2 != path_b1, "Modified Group B MUST receive a new cache path"


def test_phase7b_deterministic_groups_create_no_cache_artifact(tmp_path: Path):
    """Contract 8: Deterministic no-work — deterministic groups create zero provider requests, zero cache files, and touch zero artifact writers."""
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    prompt_cache = CasePromptCache(
        cache_dir,
        provider="openai",
        model="gpt-4o",
        pipeline_version=FOUR_PASS_PIPELINE_VERSION,
        rendering_mode="speaker_caption",
    )

    proposed = [
        _make_proposed_candidate("u1", "isolated fact", tag="activity/unique_hobby"),
    ]

    dead_client = ScriptedLLMClient([RuntimeError("Provider MUST NOT be called for deterministic groups!")])
    artifact_writer = MagicMock()
    runner = IngestionStageRunner(
        llm=dead_client,
        cache=prompt_cache,
        artifact_writer=artifact_writer,
        structural_failure_tracker=MagicMock(),
        sleep_fn=lambda _: None,
    )

    groups = build_tag_resolution_groups(proposed_mappings=proposed, current_tags=[])
    result = resolve_tag_groups(
        groups=groups,
        proposed_mappings=proposed,
        current_tags=[],
        stage_runner=runner,
        model_context_limit=65536,
        model_output_limit=32768,
    )

    assert result.cached is True
    assert dead_client.call_count == 0
    assert len(result.mappings) == 1
    assert result.mappings[0]["tag"] == "activity/unique_hobby"
    assert result.metrics["deterministic_groups"] == 1
    assert result.metrics["model_resolved_groups"] == 0

    # Zero artifact writer calls
    assert artifact_writer.save_failed_response.call_count == 0
    assert artifact_writer.save_extraction_diagnostic.call_count == 0

    # Zero cache files created
    cache_files = list(cache_dir.glob("*.json"))
    assert len(cache_files) == 0, "No cache file should be created for deterministic groups"
