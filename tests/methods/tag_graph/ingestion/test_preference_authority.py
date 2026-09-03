"""Unit tests for single-source preference authority invariants (Issue #3)."""

import pytest
from src.methods.tag_graph.ingestion.errors import StructuralResponseError
from src.methods.tag_graph.ingestion.group_resolution import validate_group_resolution_response
from src.methods.tag_graph.ingestion.mapping import enrich_mappings
from src.methods.tag_graph.ingestion.preference_tags import retained_preference_tags
from src.methods.tag_graph.ingestion.tag_grouping import build_tag_resolution_groups
from src.methods.tag_graph.ingestion.validation import (
    validate_mapping_response_generator,
)


def test_A_original_preference_correct_pass_3():
    candidates = [
        {"id": "u1", "type": "preference", "category": "extra", "content": "prefers concise answers"}
    ]
    validator = validate_mapping_response_generator(candidates)
    response_data = {"mappings": [{"candidate_id": "u1", "tag": "style/concise"}]}
    validator(response_data)

    enriched = enrich_mappings(response_data["mappings"], candidates)
    assert enriched[0]["candidate_type"] == "preference"
    assert enriched[0]["tag"] == "style/concise"
    assert "is_preference" not in enriched[0]

    groups = build_tag_resolution_groups(proposed_mappings=enriched, current_tags=[])
    res = validate_group_resolution_response(
        {
            "resolutions": [
                {
                    "candidate_ids": ["u1"],
                    "decision": "retain_proposed",
                    "reason": "concise style concept distinction",
                    "tag": "style/concise",
                }
            ]
        },
        group=groups[0],
        proposed_mappings=enriched,
    )
    assert res["resolutions"][0]["tag"] == "style/concise"
    pref_tags = retained_preference_tags(res["resolutions"], candidates)
    assert pref_tags == ["preference/style/concise"]


def test_B_original_preference_accidental_prefix_pass_3():
    candidates = [
        {"id": "u1", "type": "preference", "category": "extra", "content": "prefers concise answers"}
    ]
    validator = validate_mapping_response_generator(candidates)
    response_data = {"mappings": [{"candidate_id": "u1", "tag": "preference/style/concise"}]}
    validator(response_data)

    assert response_data["mappings"][0]["tag"] == "style/concise"
    assert "is_preference" not in response_data["mappings"][0]



    enriched = enrich_mappings(response_data["mappings"], candidates)
    assert enriched[0]["candidate_type"] == "preference"

    pref_tags = retained_preference_tags([{"candidate_ids": ["u1"], "tag": "style/concise"}], candidates)
    assert pref_tags == ["preference/style/concise"]


def test_C_non_preference_gets_preference_prefix_in_pass_3():
    candidates = [
        {"id": "u1", "type": "fact", "category": "what", "content": "uses concise answers"}
    ]
    validator = validate_mapping_response_generator(candidates)
    response_data = {"mappings": [{"candidate_id": "u1", "tag": "preference/style/concise"}]}
    validator(response_data)

    assert response_data["mappings"][0]["tag"] == "style/concise"
    assert response_data["_metrics"][
        "recovered_reserved_preference_prefixes"
    ] == 1
    assert retained_preference_tags(
        [{"candidate_ids": ["u1"], "tag": "style/concise"}],
        candidates,
    ) == []


def test_qwen_poison_preference_prefix_with_single_component_remainder_is_rejected():
    # A single-component remainder after stripping the reserved preference/
    # prefix is ambiguous. The candidate's type ("fact" here) must never be
    # used to invent a parent -- a generated "fact/joanna_likes_food" would
    # itself pass final shape validation (it's already 2 components); the
    # real problem is that the parent is guessed and unsupported by the
    # candidate. (The original bug's delayed final-validation failure came
    # from a different case: an actual "preference"-typed candidate reduced
    # to a bare one-component path, e.g. "trying_new_things_refreshing".)
    # The fix rejects the ambiguous recovery immediately, in both cases.
    candidates = [
        {
            "id": "u3",
            "type": "fact",
            "category": "what",
            "content": "Joanna likes food",
        }
    ]
    response_data = {
        "mappings": [
            {
                "candidate_id": "u3",
                "tag": "preference/joanna_likes_food",
            }
        ]
    }

    with pytest.raises(StructuralResponseError, match=r"Candidate u3 used the reserved preference/ prefix"):
        validate_mapping_response_generator(candidates)(response_data)


def test_D_enrich_mappings_preserves_original_type():
    candidates = [
        {"id": "u1", "type": "fact", "category": "what", "content": "uses concise answers"}
    ]
    mappings = [{"candidate_id": "u1", "tag": "style/concise", "is_preference": True}]
    enriched = enrich_mappings(mappings, candidates)

    assert enriched[0]["candidate_type"] == "fact"
    assert "is_preference" not in enriched[0]


def test_E_pass_4_cannot_invent_preference():
    proposed = [
        {"candidate_id": "u1", "candidate_content": "answers are concise", "candidate_type": "fact", "category": "what", "tag": "style/concise"}
    ]
    groups = build_tag_resolution_groups(proposed_mappings=proposed, current_tags=[])
    with pytest.raises(StructuralResponseError):
        validate_group_resolution_response(
            {
                "resolutions": [
                    {
                        "candidate_ids": ["u1"],
                        "decision": "retain_proposed",
                        "reason": "concise style concept distinction",
                        "tag": "preference/style/concise",
                    }
                ]
            },
            group=groups[0],
            proposed_mappings=proposed,
        )


def test_F_merged_preference_and_non_preference():
    candidates = [
        {"id": "u1", "type": "preference", "category": "extra", "content": "likes concise answers"},
        {"id": "u2", "type": "fact", "category": "what", "content": "answers are concise"},
    ]
    proposed = [
        {"candidate_id": "u1", "candidate_content": "likes concise answers", "candidate_type": "preference", "category": "extra", "tag": "style/concise"},
        {"candidate_id": "u2", "candidate_content": "answers are concise", "candidate_type": "fact", "category": "what", "tag": "style/concise"},
    ]
    groups = build_tag_resolution_groups(proposed_mappings=proposed, current_tags=[])
    res = validate_group_resolution_response(
        {
            "resolutions": [
                {
                    "candidate_ids": ["u1", "u2"],
                    "decision": "retain_proposed",
                    "reason": "merged concise style concept distinction",
                    "tag": "style/concise",
                }
            ]
        },
        group=groups[0],
        proposed_mappings=proposed,
    )

    retained = res["resolutions"]
    assert len(retained) == 1
    assert retained[0]["tag"] == "style/concise"
    assert retained[0]["candidate_ids"] == ["u1", "u2"]

    pref_tags = retained_preference_tags(retained, candidates)
    assert pref_tags == ["preference/style/concise"]


def test_G_merged_group_containing_no_preferences():
    candidates = [
        {"id": "u1", "type": "fact", "category": "what", "content": "runs fast"},
        {"id": "u2", "type": "attribute", "category": "what", "content": "runner"},
    ]
    retained = [{"candidate_ids": ["u1", "u2"], "tag": "activity/running", "is_preference": True}]
    pref_tags = retained_preference_tags(retained, candidates)
    assert pref_tags == []


def test_H_stale_is_preference_flag_ignored():
    candidates = [
        {"id": "u1", "type": "fact", "category": "what", "content": "runs fast"}
    ]
    retained = [{"candidate_ids": ["u1"], "tag": "activity/running", "is_preference": True}]
    pref_tags = retained_preference_tags(retained, candidates)
    assert pref_tags == []


def test_I_assistant_candidates_never_generate_preference():
    candidates = [
        {"id": "a1", "type": "claim", "category": "extra", "content": "response is fast"}
    ]
    retained = [{"candidate_ids": ["a1"], "tag": "claim/assistant/fast_response", "is_preference": True}]
    pref_tags = retained_preference_tags(retained, candidates)
    assert pref_tags == []
