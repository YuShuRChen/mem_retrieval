import pytest

from src.methods.tag_graph.ingestion.errors import StructuralResponseError
from src.methods.tag_graph.ingestion.validation import (
    validate_pruning_response_generator,
)


def _proposed():
    return [
        {
            "candidate_id": "u1",
            "candidate_content": "likes running",
            "candidate_type": "preference",
            "category": "what",
            "tag": "activity/jogging",
        },
        {
            "candidate_id": "a1",
            "candidate_content": "running",
            "candidate_type": "fact",
            "category": "what",
            "tag": "activity/running",
        },
        {
            "candidate_id": "a2",
            "candidate_content": "generic encouragement",
            "candidate_type": "claim",
            "category": "extra",
            "tag": "concept/encouragement",
        },
    ]


def test_pruning_retains_ids_and_allows_pruning_by_omission():
    response = {
        "mappings": [
            {
                "candidate_ids": ["u1"],
                "category": "what",
                "tag": "activity/running",
            }
        ]
    }

    validate_pruning_response_generator(_proposed())(response)

    assert response["mappings"] == [
        {
            "candidate_ids": ["u1"],
            "category": "what",
            "tag": "activity/running",
        }
    ]
    assert response["_metrics"] == {
        "proposed": 3,
        "retained": 1,
        "discarded": 2,
        "final_tags": 1,
        "merged": 0,
    }


def test_pruning_can_merge_candidates_into_one_canonical_mapping():
    response = {
        "mappings": [
            {
                "candidate_ids": ["u1", "a1"],
                "category": " WHAT ",
                "tag": "Activity/Running",
            }
        ]
    }

    validate_pruning_response_generator(_proposed())(response)

    assert response["mappings"] == [
        {
            "candidate_ids": ["u1", "a1"],
            "category": "what",
            "tag": "activity/running",
        }
    ]
    assert response["_metrics"]["retained"] == 2
    assert response["_metrics"]["final_tags"] == 1
    assert response["_metrics"]["merged"] == 1


def test_pruning_merges_duplicate_output_tags_and_their_provenance():
    response = {
        "mappings": [
            {
                "candidate_ids": ["u1"],
                "category": "what",
                "tag": "activity/running",
            },
            {
                "candidate_ids": ["a1"],
                "category": "what",
                "tag": "activity/running",
            },
        ]
    }

    validate_pruning_response_generator(_proposed())(response)

    assert response["mappings"] == [
        {
            "candidate_ids": ["u1", "a1"],
            "category": "what",
            "tag": "activity/running",
        }
    ]


@pytest.mark.parametrize(
    ("response", "message"),
    [
        (
            {
                "mappings": [
                    {
                        "candidate_ids": ["missing"],
                        "category": "what",
                        "tag": "activity/running",
                    }
                ]
            },
            "Unknown retained candidate ID",
        ),
        (
            {
                "mappings": [
                    {
                        "candidate_ids": [],
                        "category": "what",
                        "tag": "activity/running",
                    }
                ]
            },
            "at least one candidate ID",
        ),
        (
            {
                "mappings": [
                    {
                        "candidate_ids": ["u1"],
                        "category": "what",
                        "tag": "activity/running",
                    },
                    {
                        "candidate_ids": ["u1"],
                        "category": "what",
                        "tag": "activity/sprinting",
                    },
                ]
            },
            "more than one final mapping",
        ),
    ],
)
def test_pruning_rejects_invalid_candidate_provenance(response, message):
    with pytest.raises(StructuralResponseError, match=message):
        validate_pruning_response_generator(_proposed())(response)


def test_pruning_rejects_removing_every_candidate():
    with pytest.raises(
        StructuralResponseError,
        match="removed every proposed memory concept",
    ):
        validate_pruning_response_generator(_proposed())({"mappings": []})
