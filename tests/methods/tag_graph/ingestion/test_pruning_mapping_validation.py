import pytest

from src.methods.tag_graph.ingestion.errors import StructuralResponseError
from src.methods.tag_graph.ingestion.validation import (
    validate_pruning_response_generator,
)


def _proposed():
    return [
        {
            "candidate_id": "u1",
            "candidate_type": "preference",
            "category": "what",
            "tag": "activity/jogging",
        },
        {
            "candidate_id": "a1",
            "candidate_type": "fact",
            "category": "what",
            "tag": "activity/running",
        },
        {
            "candidate_id": "a2",
            "candidate_type": "claim",
            "category": "extra",
            "tag": "claim/assistant/encouraging",
        },
    ]


def test_consolidation_requires_full_coverage_and_derives_categories():
    response = {
        "mappings": {
            "Activity/Running": ["u1", "a1"],
            "claim/assistant/encouraging": ["a2"],
        }
    }

    validate_pruning_response_generator(_proposed())(response)

    assert response["mappings"] == [
        {
            "candidate_ids": ["u1", "a1"],
            "categories": ["what"],
            "tag": "activity/running",
        },
        {
            "candidate_ids": ["a2"],
            "categories": ["extra"],
            "tag": "claim/assistant/encouraging",
        },
    ]
    assert response["_metrics"] == {
        "proposed": 3,
        "retained": 3,
        "discarded": 0,
        "final_tags": 2,
        "merged": 1,
    }


def test_consolidation_preserves_ordered_category_union():
    proposed = _proposed()
    proposed[1]["category"] = "extra"
    response = {
        "mappings": {
            "activity/running": ["a1", "u1"],
            "claim/assistant/encouraging": ["a2"],
        }
    }

    validate_pruning_response_generator(proposed)(response)

    assert response["mappings"][0] == {
        "candidate_ids": ["u1", "a1"],
        "categories": ["what", "extra"],
        "tag": "activity/running",
    }


def test_canonical_cached_list_is_revalidated():
    response = {
        "mappings": {
            "activity/running": ["u1", "a1"],
            "claim/assistant/encouraging": ["a2"],
        }
    }
    validator = validate_pruning_response_generator(_proposed())
    validator(response)
    validator(response)

    assert len(response["mappings"]) == 2


@pytest.mark.parametrize(
    ("response", "message"),
    [
        (
            {"mappings": {"activity/running": ["missing"]}},
            "Unknown consolidated candidate ID",
        ),
        (
            {"mappings": {"activity/running": []}},
            "at least one candidate ID",
        ),
        (
            {
                "mappings": {
                    "activity/running": ["u1", "a1"],
                    "activity/sprinting": ["u1", "a2"],
                }
            },
            "appears more than once",
        ),
        (
            {
                "mappings": {
                    "activity/running": ["u1", "a1"],
                }
            },
            "did not assign every candidate ID exactly once",
        ),
    ],
)
def test_consolidation_rejects_invalid_coverage(response, message):
    with pytest.raises(StructuralResponseError, match=message):
        validate_pruning_response_generator(_proposed())(response)


def test_consolidation_recovers_preference_prefix_and_root_tag():
    proposed = [
        {
            "candidate_id": "u1",
            "candidate_type": "preference",
            "category": "what",
            "tag": "running",
        }
    ]
    response = {"mappings": {"preference/running": ["u1"]}}

    validate_pruning_response_generator(proposed)(response)

    assert response["mappings"] == [
        {
            "candidate_ids": ["u1"],
            "categories": ["what"],
            "tag": "running",
        }
    ]


def test_consolidation_merges_prefixed_and_base_versions_of_same_tag():
    response = {
        "mappings": {
            "preference/activity/running": ["u1"],
            "activity/running": ["a1"],
            "claim/assistant/encouraging": ["a2"],
        }
    }

    validate_pruning_response_generator(_proposed())(response)

    assert response["mappings"] == [
        {
            "candidate_ids": ["u1", "a1"],
            "categories": ["what"],
            "tag": "activity/running",
        },
        {
            "candidate_ids": ["a2"],
            "categories": ["extra"],
            "tag": "claim/assistant/encouraging",
        },
    ]


def test_gemma_poison_duplicate_tags_are_safe_in_list_form():
    proposed = [
        {
            "candidate_id": "u7",
            "candidate_type": "fact",
            "category": "what",
            "tag": "jewelry/necklace/symbolism",
        },
        {
            "candidate_id": "u9",
            "candidate_type": "fact",
            "category": "what",
            "tag": "jewelry/necklace/symbolism",
        },
    ]
    response = {
        "mappings": [
            {
                "tag": "jewelry/necklace/symbolism",
                "candidate_ids": ["u7"],
            },
            {
                "tag": "jewelry/necklace/symbolism",
                "candidate_ids": ["u9"],
            },
        ]
    }

    validate_pruning_response_generator(proposed)(response)

    assert response["mappings"] == [
        {
            "candidate_ids": ["u7", "u9"],
            "categories": ["what"],
            "tag": "jewelry/necklace/symbolism",
        }
    ]
