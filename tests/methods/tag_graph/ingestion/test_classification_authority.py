"""Unit tests enforcing LLM-only semantic classification authority (Issue #5)."""

import json
import pytest
from src.methods.tag_graph.ingestion.errors import (
    IngestionInvariantError,
    StructuralResponseError,
)
from src.llm.errors import LLMTransientError
from src.methods.tag_graph.ingestion.extraction import (
    assess_candidate,
    run_grounded_extraction,
)
from src.methods.tag_graph.ingestion.extraction_contracts import (
    CandidateAssessment,
    CandidateDisposition,
    ExtractionStatus,
)
from src.methods.tag_graph.ingestion.cache import CasePromptCache
from src.methods.tag_graph.ingestion.circuit_breaker import StructuralFailureTracker
from src.methods.tag_graph.ingestion.stage_runner import IngestionStageRunner
from tests.methods.tag_graph.ingestion.test_helpers import ScriptedLLMClient
from src.methods.tag_graph.ingestion.validation import (
    ASSISTANT_CONCEPT_TYPES,
    USER_CONCEPT_TYPES,
    normalize_category_strict,
    normalize_concept_type_strict,
)


class _Artifacts:
    def __init__(self, root):
        self.root = root
        self.diagnostics = []

    def save_failed_response(self, *, cache_path, attempt, text):
        path = self.root / f"failed-{attempt}.txt"
        path.write_text(text, encoding="utf-8")
        return path

    def save_extraction_diagnostic(self, *, pass_identity, attempt, kind, payload):
        self.diagnostics.append({"pass_identity": pass_identity, "attempt": attempt, "kind": kind, "payload": payload})
        return self.root / "diagnostic.json"


def _runner(tmp_path, responses, validation_attempts=2):
    client = ScriptedLLMClient(responses)
    runner = IngestionStageRunner(
        llm=client,
        cache=CasePromptCache(
            tmp_path,
            provider="dummy",
            model="dummy",
            pipeline_version="test",
        ),
        artifact_writer=_Artifacts(tmp_path),
        structural_failure_tracker=StructuralFailureTracker(failure_limit=20),
        log_fn=lambda _message: None,
        provider_attempts=1,
        validation_attempts=validation_attempts,
        sleep_fn=lambda _seconds: None,
    )
    return runner, client


def test_1_isolated_missing_category(tmp_path):
    runner, client = _runner(tmp_path, [
        json.dumps({
            "concepts": [
                {"type": "fact", "category": "what", "content": "owns a Tesla", "evidence": "I own a Tesla"},
                {"type": "preference", "content": "prefers morning workouts", "evidence": "I prefer morning workouts"},
            ]
        }),
        json.dumps({
            "categories": [{"repair_id": "a1_r2", "category": "what"}]
        }),
    ])

    res = run_grounded_extraction(
        runner,
        pass_identity="pass_1_user_concepts",
        prompt="prompt",
        current_source="I own a Tesla. I prefer morning workouts.",
        wrong_speaker_source="",
        allowed_types=USER_CONCEPT_TYPES,
    )

    assert res.status is ExtractionStatus.SUCCESS
    assert len(res.candidates) == 2
    assert res.candidates[1]["category"] == "what"
    assert '"repair_id": "a1_r2"' in client.calls[-1]["prompt"]
    assert '"repair_id": "a1_r1"' not in client.calls[-1]["prompt"]


def test_2_isolated_missing_type(tmp_path):
    runner, client = _runner(tmp_path, [
        json.dumps({
            "concepts": [
                {"type": "fact", "category": "what", "content": "owns a Tesla", "evidence": "I own a Tesla"},
                {"category": "what", "content": "prefers morning workouts", "evidence": "I prefer morning workouts"},
            ]
        }),
        json.dumps({
            "types": [{"repair_id": "a1_r2", "type": "preference"}]
        }),
    ])

    res = run_grounded_extraction(
        runner,
        pass_identity="pass_1_user_concepts",
        prompt="prompt",
        current_source="I own a Tesla. I prefer morning workouts.",
        wrong_speaker_source="",
        allowed_types=USER_CONCEPT_TYPES,
    )

    assert res.status is ExtractionStatus.SUCCESS
    assert len(res.candidates) == 2
    assert res.candidates[1]["type"] == "preference"
    assert '"repair_id": "a1_r2"' in client.calls[-1]["prompt"]


def test_3_invalid_type_requires_repair_never_other(tmp_path):
    runner, client = _runner(tmp_path, [
        json.dumps({
            "concepts": [
                {"type": "habit", "category": "what", "content": "runs every morning", "evidence": "I run every morning"}
            ]
        }),
        json.dumps({
            "types": [{"repair_id": "a1_r1", "type": "action"}]
        }),
    ])

    res = run_grounded_extraction(
        runner,
        pass_identity="pass_1_user_concepts",
        prompt="prompt",
        current_source="I run every morning.",
        wrong_speaker_source="",
        allowed_types=USER_CONCEPT_TYPES,
    )

    assert res.status is ExtractionStatus.SUCCESS
    assert res.candidates[0]["type"] == "action"


def test_4_invalid_category_requires_repair_never_automatic_extra(tmp_path):
    runner, client = _runner(tmp_path, [
        json.dumps({
            "concepts": [
                {"type": "fact", "category": "personal", "content": "lives in Seattle", "evidence": "I live in Seattle"}
            ]
        }),
        json.dumps({
            "categories": [{"repair_id": "a1_r1", "category": "where"}]
        }),
    ])

    res = run_grounded_extraction(
        runner,
        pass_identity="pass_1_user_concepts",
        prompt="prompt",
        current_source="I live in Seattle.",
        wrong_speaker_source="",
        allowed_types=USER_CONCEPT_TYPES,
    )

    assert res.status is ExtractionStatus.SUCCESS
    assert res.candidates[0]["category"] == "where"


def test_5_harmless_type_normalization():
    assert normalize_concept_type_strict(" Facts ", allowed_types=USER_CONCEPT_TYPES) == "fact"
    assert normalize_concept_type_strict("PREFERENCES", allowed_types=USER_CONCEPT_TYPES) == "preference"
    assert normalize_concept_type_strict("habit", allowed_types=USER_CONCEPT_TYPES) is None


def test_6_harmless_category_normalization():
    assert normalize_category_strict(" WHAT ") == "what"
    assert normalize_category_strict("WHERE") == "where"
    assert normalize_category_strict("personal") is None


def test_7_explicit_legitimate_extra(tmp_path):
    runner, client = _runner(tmp_path, [
        json.dumps({
            "concepts": [
                {"type": "fact", "category": "extra", "content": "general remark", "evidence": "general remark"}
            ]
        })
    ])

    res = run_grounded_extraction(
        runner,
        pass_identity="pass_1_user_concepts",
        prompt="prompt",
        current_source="general remark",
        wrong_speaker_source="",
        allowed_types=USER_CONCEPT_TYPES,
    )

    assert res.status is ExtractionStatus.SUCCESS
    assert client.call_count == 1
    assert res.candidates[0]["category"] == "extra"


def test_8_invalid_repair_type_raises_structural_error(tmp_path):
    runner, client = _runner(tmp_path, [
        json.dumps({
            "concepts": [
                {"type": "habit", "category": "what", "content": "runs every morning", "evidence": "I run every morning"}
            ]
        }),
        json.dumps({
            "types": [{"repair_id": "a1_r1", "type": "banana"}]
        }),
    ])

    res = run_grounded_extraction(
        runner,
        pass_identity="pass_1_user_concepts",
        prompt="prompt",
        current_source="I run every morning.",
        wrong_speaker_source="",
        allowed_types=USER_CONCEPT_TYPES,
    )

    assert res.status is ExtractionStatus.PERMANENT_FAILURE
    assert len(res.candidates) == 0


def test_9_invalid_repair_category_raises_structural_error(tmp_path):
    runner, client = _runner(tmp_path, [
        json.dumps({
            "concepts": [
                {"type": "fact", "category": "personal", "content": "lives in Seattle", "evidence": "I live in Seattle"}
            ]
        }),
        json.dumps({
            "categories": [{"repair_id": "a1_r1", "category": "personal_info"}]
        }),
    ])

    res = run_grounded_extraction(
        runner,
        pass_identity="pass_1_user_concepts",
        prompt="prompt",
        current_source="I live in Seattle.",
        wrong_speaker_source="",
        allowed_types=USER_CONCEPT_TYPES,
    )

    assert res.status is ExtractionStatus.PERMANENT_FAILURE
    assert len(res.candidates) == 0


def test_10_subset_repair_sends_only_invalid_ids(tmp_path):
    runner, client = _runner(tmp_path, [
        json.dumps({
            "concepts": [
                {"type": "fact", "category": "what", "content": "fact 1", "evidence": "fact 1"},
                {"type": "fact", "category": "what", "content": "fact 2", "evidence": "fact 2"},
                {"type": "bad_type", "category": "what", "content": "fact 3", "evidence": "fact 3"},
                {"type": "fact", "category": "bad_cat", "content": "fact 4", "evidence": "fact 4"},
                {"type": "fact", "category": "what", "content": "fact 5", "evidence": "fact 5"},
            ]
        }),
        json.dumps({"types": [{"repair_id": "a1_r3", "type": "fact"}]}),
        json.dumps({"categories": [{"repair_id": "a1_r4", "category": "what"}]}),
    ])

    res = run_grounded_extraction(
        runner,
        pass_identity="pass_1_user_concepts",
        prompt="prompt",
        current_source="fact 1 fact 2 fact 3 fact 4 fact 5",
        wrong_speaker_source="",
        allowed_types=USER_CONCEPT_TYPES,
    )

    assert res.status is ExtractionStatus.SUCCESS
    assert len(res.candidates) == 5
    type_repair_prompt = client.calls[1]["prompt"]
    assert '"repair_id": "a1_r3"' in type_repair_prompt
    assert '"repair_id": "a1_r1"' not in type_repair_prompt


def test_11_both_fields_missing(tmp_path):
    runner, client = _runner(tmp_path, [
        json.dumps({
            "concepts": [
                {"content": "likes tea", "evidence": "likes tea"}
            ]
        }),
        json.dumps({"types": [{"repair_id": "a1_r1", "type": "preference"}]}),
        json.dumps({"categories": [{"repair_id": "a1_r1", "category": "what"}]}),
    ])

    res = run_grounded_extraction(
        runner,
        pass_identity="pass_1_user_concepts",
        prompt="prompt",
        current_source="likes tea",
        wrong_speaker_source="",
        allowed_types=USER_CONCEPT_TYPES,
    )

    assert res.status is ExtractionStatus.SUCCESS
    assert res.candidates[0] == {
        "type": "preference",
        "category": "what",
        "content": "likes tea",
        "evidence": "likes tea",
    }


def test_12_missing_type_plus_bad_evidence(tmp_path):
    runner, client = _runner(tmp_path, [
        json.dumps({
            "concepts": [
                {"category": "what", "content": "likes apples", "evidence": "likes ... apples"}
            ]
        }),
        json.dumps({"repairs": [{"repair_id": "a1_r1", "status": "repaired", "evidence": "likes red apples"}]}),
        json.dumps({"types": [{"repair_id": "a1_r1", "type": "preference"}]}),
    ])



    res = run_grounded_extraction(
        runner,
        pass_identity="pass_1_user_concepts",
        prompt="prompt",
        current_source="likes red apples",
        wrong_speaker_source="",
        allowed_types=USER_CONCEPT_TYPES,
    )

    assert res.status is ExtractionStatus.SUCCESS
    assert res.candidates[0]["type"] == "preference"
    assert res.candidates[0]["evidence"] == "likes red apples"


def test_13_partial_repair_failure_drops_only_unresolved(tmp_path):
    runner, client = _runner(tmp_path, [
        json.dumps({
            "concepts": [
                {"type": "fact", "category": "what", "content": "good one", "evidence": "good one"},
                {"type": "fact", "category": "bad_cat", "content": "bad cat", "evidence": "bad cat"},
            ]
        }),
        json.dumps({"categories": [{"repair_id": "a1_r2", "category": "invalid_cat"}]}),
    ])

    res = run_grounded_extraction(
        runner,
        pass_identity="pass_1_user_concepts",
        prompt="prompt",
        current_source="good one bad cat",
        wrong_speaker_source="",
        allowed_types=USER_CONCEPT_TYPES,
    )

    assert res.status is ExtractionStatus.PARTIAL_SUCCESS
    assert len(res.candidates) == 1
    assert res.candidates[0]["content"] == "good one"


def test_14_all_unresolved_transient_error_propagates(tmp_path):
    runner, client = _runner(tmp_path, [
        json.dumps({
            "concepts": [
                {"type": "fact", "category": "bad_cat", "content": "bad cat", "evidence": "bad cat"}
            ]
        }),
        LLMTransientError("429 Rate Limit Exceeded"),
    ])

    with pytest.raises(LLMTransientError):
        run_grounded_extraction(
            runner,
            pass_identity="pass_1_user_concepts",
            prompt="prompt",
            current_source="bad cat",
            wrong_speaker_source="",
            allowed_types=USER_CONCEPT_TYPES,
        )


def test_15_assistant_repair_rejects_preference(tmp_path):
    runner, client = _runner(tmp_path, [
        json.dumps({
            "concepts": [
                {"type": "bad_type", "category": "what", "content": "suggested route", "evidence": "suggested route"}
            ]
        }),
        json.dumps({"types": [{"repair_id": "a1_r1", "type": "preference"}]}),
    ])

    res = run_grounded_extraction(
        runner,
        pass_identity="pass_2_assistant_concepts",
        prompt="prompt",
        current_source="suggested route",
        wrong_speaker_source="",
        allowed_types=ASSISTANT_CONCEPT_TYPES,
    )

    assert res.status is ExtractionStatus.PERMANENT_FAILURE
    assert len(res.candidates) == 0


def test_16_legacy_compatibility_helpers_reject_unresolved_classifications():
    from src.methods.tag_graph.ingestion.concepts import validate_concepts
    from src.methods.tag_graph.ingestion.validation import (
        normalize_concept_entry,
        validate_concept_response_generator,
    )

    # 1. validate_concept_response_generator raises StructuralResponseError on missing classification
    v = validate_concept_response_generator(
        source_text="I like tea",
        history_context="",
        allowed_types=USER_CONCEPT_TYPES,
    )
    with pytest.raises(StructuralResponseError):
        v({"concepts": [{"content": "likes tea", "evidence": "I like tea"}]})

    # 2. normalize_concept_entry returns None for missing or invalid classification
    assert normalize_concept_entry(
        {"type": "fact", "content": "tea", "evidence": "tea"},
        allowed_types=USER_CONCEPT_TYPES,
    ) is None  # missing category
    assert normalize_concept_entry(
        {"category": "what", "content": "tea", "evidence": "tea"},
        allowed_types=USER_CONCEPT_TYPES,
    ) is None  # missing type
    assert normalize_concept_entry(
        {"type": "habit", "category": "what", "content": "tea", "evidence": "tea"},
        allowed_types=USER_CONCEPT_TYPES,
    ) is None  # invalid type

    # 3. concepts.validate_concepts filters out candidates with unresolved classifications
    res = validate_concepts(
        [
            {"type": "fact", "category": "what", "content": "valid fact", "evidence": "I like tea"},
            {"content": "unresolved candidate", "evidence": "I like tea"},
        ],
        source_text="I like tea",
        allowed_types=USER_CONCEPT_TYPES,
    )
    assert len(res) == 1
    assert res[0]["content"] == "valid fact"


def test_17_package_invariant_no_deterministic_classification_fallbacks():
    from src.methods.tag_graph.ingestion.concepts import validate_concepts
    from src.methods.tag_graph.ingestion.validation import normalize_concept_entry

    # Invariant: No final Pass 1/2 candidate can contain type="other" as a fallback,
    # and no final category="extra" can arise because category was missing/invalid.

    res = normalize_concept_entry(
        {"type": "bad_type", "category": "bad_cat", "content": "test", "evidence": "test"}
    )
    assert res is None

    raw_concepts = [
        {"type": "habit", "category": "personal", "content": "test content", "evidence": "test content"}
    ]
    res_vc = validate_concepts(
        raw_concepts,
        source_text="test content",
        allowed_types=USER_CONCEPT_TYPES,
    )
    assert len(res_vc) == 0


def test_18_legacy_5w_types_rejected_in_pass12():
    from src.methods.tag_graph.ingestion.validation import (
        ASSISTANT_CONCEPT_TYPES,
        USER_CONCEPT_TYPES,
        normalize_category_strict,
        normalize_concept_type_strict,
    )

    # Legacy 5W strings are rejected as concept types
    assert normalize_concept_type_strict("what", allowed_types=USER_CONCEPT_TYPES) is None
    assert normalize_concept_type_strict("extra", allowed_types=USER_CONCEPT_TYPES) is None
    assert normalize_concept_type_strict("who", allowed_types=ASSISTANT_CONCEPT_TYPES) is None

    # Legacy 5W strings remain valid categories
    assert normalize_category_strict("what") == "what"
    assert normalize_category_strict("extra") == "extra"
    assert normalize_category_strict("who") == "who"


def test_19_downstream_category_strictness():
    from src.methods.tag_graph.ingestion.prompts import (
        format_concept_mapping_prompt,
        select_mapping_ontology,
    )
    from src.methods.tag_graph.ingestion.validation import (
        validate_mapping_response_generator,
    )

    # Invalid retained input is a deterministic local invariant, unlike an
    # invalid provider response from the mapping validator below.
    bad_cand = [{"id": "u1", "type": "fact", "category": "invalid_cat", "content": "tea"}]
    with pytest.raises(IngestionInvariantError):
        sel = select_mapping_ontology("tea", [])
        format_concept_mapping_prompt(candidates=bad_cand, selection=sel)


    # Pass 3 validate_mapping_response_generator raises StructuralResponseError on invalid candidate category
    validator_p3 = validate_mapping_response_generator(bad_cand)
    with pytest.raises(StructuralResponseError):
        validator_p3({"mappings": [{"candidate_id": "u1", "tag": "food/tea"}]})

    # Pass 4 build_tag_resolution_groups raises GroupResolutionError on candidate with invalid category
    from src.methods.tag_graph.ingestion.tag_grouping import build_tag_resolution_groups
    from src.methods.tag_graph.ingestion.errors import GroupResolutionError
    bad_prop = [{"candidate_id": "u1", "candidate_content": "tea", "candidate_type": "fact", "category": "invalid_cat", "tag": "food/tea"}]
    with pytest.raises(GroupResolutionError):
        build_tag_resolution_groups(proposed_mappings=bad_prop, current_tags=[])


def test_20_structured_facts_invariants():
    from src.methods.tag_graph.ingestion.structured_candidates import KIND_TYPE_MAP
    from src.methods.tag_graph.ingestion.structured_fact_gating import gate_structured_facts
    from src.methods.tag_graph.ingestion.structured_facts import (
        StructuredFact,
        StructuredFactKind,
        StructuredFactSource,
    )

    # 1. Total coverage of StructuredFactKind in KIND_TYPE_MAP
    assert set(KIND_TYPE_MAP.keys()) == set(StructuredFactKind)

    # 2. Relevance gate raises ValueError if fact.source != source
    fact = StructuredFact(
        kind=StructuredFactKind.COUNT,
        source=StructuredFactSource.USER,
        content="3 items",
        evidence="3 items",
        start=0,
        end=7,
        normalized={"value": 3},
    )
    with pytest.raises(ValueError, match="StructuredFact source does not match"):
        gate_structured_facts(
            facts=[fact],
            selected_candidates=[],
            source_text="3 items",
            source=StructuredFactSource.ASSISTANT,
        )

