import json

from src.llm.dummy import DummyLLMClient
from src.methods.tag_graph.ingestion.prompts import (
    format_concept_mapping_prompt,
    format_pruning_prompt,
)


def test_mapping_uses_only_actual_memory_candidate_section():
    prompt = format_concept_mapping_prompt(
        [
            {"id": "u1", "type": "fact", "category": "what", "content": "internet speed"},
            {"id": "a1", "type": "recommendation", "category": "what", "content": "networkx"},

        ],
        [],
        "user text",
        "assistant text",
    )

    response = DummyLLMClient().generate(prompt)
    mappings = json.loads(response.text)["mappings"]

    assert [mapping["candidate_id"] for mapping in mappings] == ["u1", "a1"]
    assert all(set(mapping) == {"candidate_id", "tag"} for mapping in mappings)


def test_pruning_returns_current_candidate_ids_mapping_schema():
    proposed = [
        {
            "candidate_id": "u1",
            "candidate_content": "internet speed",
            "candidate_type": "fact",
            "category": "what",
            "tag": "internet/speed",
        },
        {
            "candidate_id": "a1",
            "candidate_content": "networkx",
            "candidate_type": "recommendation",
            "category": "what",
            "tag": "software/networkx",
        },
    ]
    prompt = format_pruning_prompt(proposed, [])

    response = DummyLLMClient().generate(prompt)

    assert json.loads(response.text) == {
        "mappings": {
            "internet/speed": ["u1"],
            "software/networkx": ["a1"],
        },
    }
