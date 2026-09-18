import pytest
from src.methods.tag_graph.ingestion.errors import StructuralResponseError
from src.methods.tag_graph.ingestion.group_resolution import validate_group_resolution_response
from src.methods.tag_graph.ingestion.tag_grouping import build_tag_resolution_groups


def _proposed():
    return [
        {
            "candidate_id": "u1",
            "candidate_content": "running fast daily",
            "candidate_type": "preference",
            "category": "what",
            "tag": "activity/running",
        },
        {
            "candidate_id": "a1",
            "candidate_content": "running outdoors daily",
            "candidate_type": "fact",
            "category": "what",
            "tag": "activity/running",
        },
    ]


def test_group_resolution_validation_success():
    props = _proposed()
    groups = build_tag_resolution_groups(proposed_mappings=props, current_tags=["activity/running"])
    g = groups[0]

    response = {
        "resolutions": [
            {
                "candidate_ids": ["u1", "a1"],
                "decision": "reuse_existing",
                "reason": "both candidates represent running or jogging activity",
                "tag": "activity/running",
            }
        ]
    }

    res = validate_group_resolution_response(response, group=g, proposed_mappings=props)
    assert res["resolutions"][0]["candidate_ids"] == ["u1", "a1"]
    assert res["resolutions"][0]["tag"] == "activity/running"


def test_group_resolution_validation_incomplete_partition_fails():
    props = _proposed()
    groups = build_tag_resolution_groups(proposed_mappings=props, current_tags=["activity/running"])
    g = groups[0]

    incomplete = {
        "resolutions": [
            {
                "candidate_ids": ["u1"],
                "decision": "reuse_existing",
                "reason": "only u1 assigned",
                "tag": "activity/running",
            }
        ]
    }

    with pytest.raises(StructuralResponseError):
        validate_group_resolution_response(incomplete, group=g, proposed_mappings=props)
