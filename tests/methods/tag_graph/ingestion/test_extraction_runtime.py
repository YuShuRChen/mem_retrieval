import hashlib
import json

import pytest

from src.methods.tag_graph.ingestion.cache import CasePromptCache
from src.llm.errors import LLMTimeoutError
from src.llm.base import LLMResponse
from src.methods.tag_graph.ingestion.circuit_breaker import StructuralFailureTracker
from src.methods.tag_graph.ingestion.extraction import (
    _result_from_cached_envelope,
    run_grounded_extraction,
)
from src.methods.tag_graph.ingestion.extraction_contracts import (
    EVIDENCE_MATCHER_VERSION,
    EXTRACTION_POLICY_VERSION,
    EXTRACTION_SCHEMA_VERSION,
    REPAIR_POLICY_VERSION,
    EvidenceStatus,
    ExtractionFailure,
    ExtractionStatus,
)
from src.methods.tag_graph.ingestion.stage_runner import IngestionStageRunner
from tests.methods.tag_graph.ingestion.test_helpers import ScriptedLLMClient


class _Artifacts:
    def __init__(self, root):
        self.root = root
        self.diagnostics = []

    def save_failed_response(self, *, cache_path, attempt, text):
        path = self.root / f"failed-{attempt}.txt"
        path.write_text(text, encoding="utf-8")
        return path

    def save_extraction_diagnostic(
        self,
        *,
        pass_identity,
        attempt,
        kind,
        payload,
    ):
        self.diagnostics.append({
            "pass_identity": pass_identity,
            "attempt": attempt,
            "kind": kind,
            "payload": payload,
        })
        return self.root / "diagnostic.json"


def _runner(tmp_path, responses, *, attempts=3):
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
        structural_failure_tracker=StructuralFailureTracker(
            failure_limit=20,
        ),
        log_fn=lambda _message: None,
        provider_attempts=1,
        validation_attempts=attempts,
        sleep_fn=lambda _seconds: None,
    )
    return runner, client


def _candidate(content, evidence=None, concept_type="fact", category="what"):
    result = {
        "type": concept_type,
        "category": category,
        "content": content,
    }
    if evidence is not None:
        result["evidence"] = evidence
    return result


def _response(*candidates, non_memory_tags=None):
    return json.dumps({
        "concepts": list(candidates),
        "non_memory_tags": list(non_memory_tags or []),
    })


def _non_memory_response(tag, evidence):
    return _response(non_memory_tags=[{"tag": tag, "evidence": evidence}])


def _length_limited_response(text):
    return LLMResponse(
        prompt="base extraction prompt",
        text=text,
        date="2026-10-11",
        extra_info={"choices": [{"finish_reason": "length"}]},
    )


def _unsupported_repairs(*repair_ids):
    return json.dumps({
        "repairs": [
            {"repair_id": repair_id, "status": "unsupported"}
            for repair_id in repair_ids
        ],
    })


def _aggregate_support(repair_id, status="supported"):
    return json.dumps({
        "supports": [{"repair_id": repair_id, "status": status}],
    })


def _run(runner, source="I like apples and tea.", *, source_format="plain"):
    return run_grounded_extraction(
        runner,
        pass_identity="pass_1_user_concepts",
        prompt="base extraction prompt",
        current_source=source,
        previous_context="I like grapes.",
        source_format=source_format,
        allowed_types={"fact", "preference", "other"},
        log_fn=lambda _message: None,
    )


def test_majority_invalid_gets_complete_retry_and_preserves_valid(tmp_path):
    runner, client = _runner(tmp_path, [
        _response(
            _candidate("I like apples", "I like apples"),
            _candidate("likes grapes", "I like grapes"),
            _candidate("likes pears", "I like pears"),
        ),
        _unsupported_repairs("a1_r3"),
        _response(
            _candidate("I like apples", "I like apples"),
            _candidate("tea", "tea"),
        ),
    ])

    result = _run(runner)

    assert client.call_count == 3
    assert [item["content"] for item in result.candidates] == [
        "I like apples",
        "tea",
    ]
    assert result.status is ExtractionStatus.PARTIAL_SUCCESS
    assert result.diagnostics.full_retry_count == 1
    assert len(runner.artifact_writer.diagnostics) == 1
    assert runner.artifact_writer.diagnostics[0]["kind"] == "recovery"


def test_provider_failure_preserves_owning_extraction_pass(tmp_path):
    runner, _client = _runner(tmp_path, [LLMTimeoutError("temporary")], attempts=1)

    with pytest.raises(LLMTimeoutError) as raised:
        _run(runner)

    assert raised.value.ingestion_stage == "pass_1_user_concepts"


@pytest.mark.parametrize(
    ("source", "expected_evidence", "expected_tag", "pass_identity"),
    [
        (
            " \n...\t",
            "...",
            "closing_or_filler",
            "pass_1_user_concepts",
        ),
        (
            "EmptyMarkdownContent",
            "EmptyMarkdownContent",
            "format_or_navigation_language",
            "pass_2_assistant_concepts",
        ),
        (
            "[No response, as the conversation has ended]",
            "[No response, as the conversation has ended]",
            "closing_or_filler",
            "pass_1_user_concepts",
        ),
    ],
)
def test_known_empty_source_artifacts_bypass_llm(
    tmp_path,
    source,
    expected_evidence,
    expected_tag,
    pass_identity,
):
    runner, client = _runner(tmp_path, [])

    result = run_grounded_extraction(
        runner,
        pass_identity=pass_identity,
        prompt=f"prompt for {pass_identity}",
        current_source=source,
        allowed_types={"fact", "recommendation"},
        log_fn=lambda _message: None,
    )

    assert client.call_count == 0
    assert result.status is ExtractionStatus.SUCCESS_EMPTY
    assert result.candidates == []
    assert result.non_memory_tags == [{
        "tag": expected_tag,
        "evidence": expected_evidence,
    }]
    assert result.diagnostics.recovery_outcome == "known_empty_source_artifact"
    recovery = runner.artifact_writer.diagnostics[-1]["payload"]
    event = next(
        item for item in recovery["events"]
        if item["kind"] == "known_empty_source_artifact"
    )
    assert event["llm_called"] is False
    assert event["evidence"] == expected_evidence


def test_known_empty_source_artifact_must_match_complete_source(tmp_path):
    source = "The literal placeholder is EmptyMarkdownContent."
    runner, client = _runner(tmp_path, [
        _response(_candidate(
            "literal EmptyMarkdownContent placeholder",
            "EmptyMarkdownContent",
        )),
    ])

    result = _run(runner, source=source)

    assert client.call_count == 1
    assert result.status is ExtractionStatus.SUCCESS
    assert result.candidates[0]["content"] == (
        "literal EmptyMarkdownContent placeholder"
    )


def test_output_limit_salvages_completed_grounded_non_memory_label(tmp_path):
    truncated = (
        '{"concepts": [], "non_memory_tags": ['
        '{"tag": "request_or_question_only", '
        '"evidence": "Where did I start pasting?"}, '
        '{"tag": "closing_or_filler", "evidence": "lolololol'
    )
    runner, client = _runner(tmp_path, [
        _length_limited_response(truncated),
    ])

    result = _run(
        runner,
        source="Where did I start pasting? lololololololol",
    )

    assert client.call_count == 1
    assert result.status is ExtractionStatus.SUCCESS_EMPTY
    assert result.candidates == []
    assert result.non_memory_tags == [{
        "tag": "request_or_question_only",
        "evidence": "Where did I start pasting?",
    }]
    assert (
        result.diagnostics.recovery_outcome
        == "salvaged_truncated_empty_extraction"
    )


def test_longmemeval_export_label_is_grounded_without_prompt_retry(tmp_path):
    runner, client = _runner(tmp_path, [
        _non_memory_response("generic_greeting", "hi"),
    ])

    result = _run(
        runner,
        source="hi1 / 1",
        source_format="longmemeval_export_v1",
    )

    assert client.call_count == 1
    assert result.status is ExtractionStatus.SUCCESS_EMPTY
    assert result.non_memory_tags == [{
        "tag": "generic_greeting",
        "evidence": "hi",
    }]


def test_rendered_markdown_evidence_is_canonicalized_to_raw_source(tmp_path):
    source = "styling\\_tip: Wear boots.\nsearch\\_query: black boots"
    runner, client = _runner(tmp_path, [
        _response(_candidate(
            "wear boots and search for black boots",
            "styling_tip: Wear boots. search_query: black boots",
        )),
    ])

    result = _run(runner, source=source)

    assert client.call_count == 1
    assert result.status is ExtractionStatus.SUCCESS
    assert result.candidates[0]["evidence"] == source


@pytest.mark.parametrize(
    "truncated,source",
    [
        (
            '{"concepts": [{"type": "fact"}], "non_memory_tags": ['
            '{"tag": "request_or_question_only", "evidence": "Question?"}',
            "Question?",
        ),
        (
            '{"concepts": [{"type": "fact", "content": "unfinished',
            "Question?",
        ),
        (
            '{"concepts": [], "non_memory_tags": ['
            '{"tag": "request_or_question_only", "evidence": "invented"}, '
            '{"tag": "closing_or_filler", "evidence": "unfinished',
            "Question?",
        ),
        (
            '{"concepts": [], "non_memory_tags": ['
            '{"tag": "request_or_question_only", "evidence": "unfinished',
            "Question?",
        ),
    ],
)
def test_output_limit_salvage_refuses_unsafe_partial_responses(
    tmp_path, truncated, source
):
    fallback = _non_memory_response("request_or_question_only", source)
    runner, client = _runner(tmp_path, [
        _length_limited_response(truncated),
        fallback,
    ], attempts=2)

    result = _run(runner, source=source)

    assert client.call_count == 2
    assert result.status is ExtractionStatus.SUCCESS_EMPTY
    assert result.diagnostics.full_retry_count == 1


@pytest.mark.parametrize(
    "pass_identity",
    ("pass_1_user_concepts", "pass_2_assistant_concepts"),
)
def test_provider_failure_during_classification_repair_preserves_pass(
    tmp_path, pass_identity
):
    runner, _client = _runner(tmp_path, [
        json.dumps({
            "concepts": [{
                "category": "what",
                "content": "I like apples",
                "evidence": "I like apples",
            }],
        }),
        LLMTimeoutError("temporary"),
    ], attempts=1)

    with pytest.raises(LLMTimeoutError) as raised:
        run_grounded_extraction(
            runner,
            pass_identity=pass_identity,
            prompt="base extraction prompt",
            current_source="I like apples",
            allowed_types={"fact", "preference", "other"},
            log_fn=lambda _message: None,
        )

    assert raised.value.ingestion_stage == pass_identity


def test_minority_missing_evidence_uses_one_batched_repair(tmp_path):
    runner, client = _runner(tmp_path, [
        _response(
            _candidate("I like apples", "I like apples"),
            _candidate("likes tea"),
        ),
        json.dumps({
            "repairs": [{
                "repair_id": "a1_r2",
                "status": "repaired",
                "evidence": "tea",
            }],
        }),
    ])

    result = _run(runner)

    assert client.call_count == 2
    assert len(result.candidates) == 2
    assert result.status is ExtractionStatus.SUCCESS
    assert result.diagnostics.llm_repair_count == 1
    assert len(runner.artifact_writer.diagnostics) == 1


def test_evidence_not_found_gets_one_strict_evidence_only_repair(tmp_path):
    runner, client = _runner(tmp_path, [
        _response(
            _candidate("likes apples", "I like apples"),
            _candidate("likes tea", "the tea preference"),
        ),
        json.dumps({
            "repairs": [{
                "repair_id": "a1_r2",
                "status": "repaired",
                "evidence": "I like tea",
            }],
        }),
    ])

    result = _run(runner, source="I like apples and I like tea.")

    assert client.call_count == 2
    assert result.status is ExtractionStatus.SUCCESS
    assert [candidate["content"] for candidate in result.candidates] == [
        "likes apples",
        "likes tea",
    ]
    assert result.candidates[1]["evidence"] == "I like tea"
    repair_prompt = client.calls[1]["prompt"]
    assert '"rejected_evidence": "the tea preference"' in repair_prompt
    assert "Current source:\nI like apples and I like tea." in repair_prompt
    assert "one exact contiguous span" in repair_prompt


def test_structured_list_aggregate_is_preserved_with_exact_range(tmp_path):
    source = "\n".join([
        "1. Welcome to our city.",
        "2. The terminal is straight ahead.",
        "3. Your driver is waiting outside.",
        "25. Please wear your mask.",
    ])
    runner, client = _runner(tmp_path, [
        _response(_candidate(
            "useful phrases for airport drivers",
            "1. Welcome to our city. ... 25. Please wear your mask.",
            concept_type="recommendation",
        )),
        _aggregate_support("a1_r1"),
    ])

    result = run_grounded_extraction(
        runner,
        pass_identity="pass_2_assistant_concepts",
        prompt="assistant extraction prompt",
        current_source=source,
        wrong_speaker_source="Give me 25 airport-driver phrases.",
        allowed_types={"fact", "recommendation"},
        log_fn=lambda _message: None,
    )

    assert client.call_count == 2
    assert result.status is ExtractionStatus.SUCCESS
    assert result.diagnostics.full_retry_count == 0
    assert result.candidates == [{
        "type": "recommendation",
        "category": "what",
        "content": "useful phrases for airport drivers",
        "evidence": source,
        "_aggregate_range_reconstruction": True,
    }]
    support_prompt = client.calls[1]["prompt"]
    assert "unchanged aggregate concept" in support_prompt
    assert json.dumps(source, ensure_ascii=False)[1:-1] in support_prompt
    diagnostic = runner.artifact_writer.diagnostics[-1]["payload"]
    event = next(
        item for item in diagnostic["events"]
        if item["kind"] == "aggregate_range_reconstruction"
    )
    assert event["candidates"][0]["fragment_spans"][0][0] == 0
    assert event["candidates"][0]["fragment_spans"][-1][1] == len(source)
    assert event["candidates"][0]["support_status"] == "supported"

    resumed_runner, resumed_client = _runner(tmp_path, [])
    resumed = run_grounded_extraction(
        resumed_runner,
        pass_identity="pass_2_assistant_concepts",
        prompt="assistant extraction prompt",
        current_source=source,
        wrong_speaker_source="Give me 25 airport-driver phrases.",
        allowed_types={"fact", "recommendation"},
        log_fn=lambda _message: None,
    )
    assert resumed.cached is True
    assert resumed_client.call_count == 0
    assert resumed.candidates == result.candidates


def test_aggregate_reconstruction_rejects_ambiguous_fragments(tmp_path):
    source = "\n".join([
        "1. Repeat this phrase.",
        "2. Repeat this phrase.",
        "3. Finish here.",
    ])
    runner, client = _runner(tmp_path, [
        _response(_candidate(
            "aggregate recommendation",
            "Repeat this phrase. ... 3. Finish here.",
            concept_type="recommendation",
        )),
        _unsupported_repairs("a1_r1"),
    ], attempts=1)

    with pytest.raises(ExtractionFailure):
        run_grounded_extraction(
            runner,
            pass_identity="pass_2_assistant_concepts",
            prompt="assistant extraction prompt",
            current_source=source,
            allowed_types={"recommendation"},
            log_fn=lambda _message: None,
        )

    assert client.call_count == 2
    assert "Verify whether each unchanged aggregate concept" not in client.calls[1]["prompt"]


def test_unsupported_aggregate_uses_ordinary_evidence_repair(tmp_path):
    source = "\n".join([
        "Useful phrases:",
        "1. Welcome to our city.",
        "2. The terminal is straight ahead.",
        "3. Please wear your mask.",
    ])
    runner, client = _runner(tmp_path, [
        _response(_candidate(
            "airport driver phrase recommendations",
            "1. Welcome to our city. ... 3. Please wear your mask.",
        )),
        _aggregate_support("a1_r1", status="unsupported"),
        json.dumps({
            "repairs": [{
                "repair_id": "a1_r1",
                "status": "repaired",
                "evidence": "Useful phrases:",
            }],
        }),
    ])

    result = run_grounded_extraction(
        runner,
        pass_identity="pass_2_assistant_concepts",
        prompt="assistant extraction prompt",
        current_source=source,
        allowed_types={"fact"},
        log_fn=lambda _message: None,
    )

    assert client.call_count == 3
    assert result.status is ExtractionStatus.SUCCESS
    assert result.candidates[0]["content"] == "airport driver phrase recommendations"
    assert result.candidates[0]["evidence"] == "Useful phrases:"
    assert "_aggregate_range_reconstruction" not in result.candidates[0]


def test_exhausted_grounding_can_preserve_candidate_free_note(tmp_path):
    runner, client = _runner(tmp_path, [
        _response(_candidate("likes tea", "invented quote")),
        _unsupported_repairs("a1_r1"),
    ], attempts=1)
    runner.fallback_exhausted_extraction_to_empty = True

    result = _run(runner, source="I like tea.")

    assert client.call_count == 2
    assert result.status is ExtractionStatus.SUCCESS_EMPTY
    assert result.candidates == []
    assert result.diagnostics.recovery_outcome == (
        "zero_usable_candidates_after_validation_exhausted_to_empty"
    )


@pytest.mark.parametrize(
    "pass_identity",
    [
        "pass_1_user_concepts",
        "pass_2_assistant_concepts",
    ],
)
def test_aggregate_range_reconstruction_applies_to_both_speakers(
    tmp_path, pass_identity
):
    source = "First item. Supporting middle sentence. Third item."
    runner, client = _runner(tmp_path, [
        _response(_candidate("summary", "First item ... Third item")),
        _aggregate_support("a1_r1"),
    ])

    result = run_grounded_extraction(
        runner,
        pass_identity=pass_identity,
        prompt="extraction prompt",
        current_source=source,
        allowed_types={"fact"},
        log_fn=lambda _message: None,
    )

    assert client.call_count == 2
    assert result.candidates[0]["content"] == "summary"
    assert result.candidates[0]["evidence"] == source[:-1]


def test_evidence_repair_is_revalidated_and_attempted_only_once(tmp_path):
    runner, client = _runner(tmp_path, [
        _response(_candidate("likes tea", "first invented quote")),
        json.dumps({
            "repairs": [{
                "repair_id": "a1_r1",
                "status": "repaired",
                "evidence": "second invented quote",
            }],
        }),
        _response(_candidate("likes tea", "third invented quote")),
    ], attempts=2)

    with pytest.raises(ExtractionFailure) as failure:
        _run(runner, source="I like tea.")

    assert failure.value.reason == "zero_usable_candidates_after_validation"
    assert client.call_count == 3
    assert "Repair only the requested field" in client.calls[1]["prompt"]
    assert "Repair only the requested field" not in client.calls[2]["prompt"]


def test_provider_failure_during_optional_repair_is_partial_success(tmp_path):
    runner, _client = _runner(tmp_path, [
        _response(
            _candidate("I like apples", "I like apples"),
            _candidate("likes tea"),
        ),
        LLMTimeoutError("timed out"),
    ])

    result = _run(runner)

    assert result.status is ExtractionStatus.PARTIAL_SUCCESS
    assert [item["content"] for item in result.candidates] == [
        "I like apples",
    ]
    assert result.diagnostics.recovery_outcome == "candidate_repair_failed"

    resumed_runner, resumed_client = _runner(tmp_path, [])
    resumed = _run(resumed_runner)
    assert resumed.status is ExtractionStatus.PARTIAL_SUCCESS
    assert resumed.cached is True
    assert resumed_client.call_count == 0


def test_provider_failure_during_full_retry_preserves_existing_work(tmp_path):
    runner, _client = _runner(tmp_path, [
        _response(
            _candidate("I like apples", "I like apples"),
            _candidate("likes grapes", "I like grapes"),
            _candidate("likes pears", "I like pears"),
        ),
        _unsupported_repairs("a1_r3"),
        LLMTimeoutError("timed out"),
    ])

    result = _run(runner)

    assert result.status is ExtractionStatus.PARTIAL_SUCCESS
    assert [item["content"] for item in result.candidates] == [
        "I like apples",
    ]
    assert (
        result.diagnostics.recovery_outcome
        == "provider_failure_during_recovery"
    )


def test_retry_empty_keeps_candidates_already_preserved(tmp_path):
    runner, _client = _runner(tmp_path, [
        _response(
            _candidate("I like apples", "I like apples"),
            _candidate("likes grapes", "I like grapes"),
            _candidate("likes pears", "I like pears"),
        ),
        _unsupported_repairs("a1_r3"),
        _non_memory_response("generic_greeting", "Hello"),
    ])

    result = _run(runner, source="Hello. I like apples and tea.")

    assert result.status is ExtractionStatus.PARTIAL_SUCCESS
    assert [item["content"] for item in result.candidates] == [
        "I like apples",
    ]


def test_retry_empty_can_correct_an_all_invalid_response(tmp_path):
    runner, _client = _runner(tmp_path, [
        _response(_candidate("likes pears", "I like pears")),
        _unsupported_repairs("a1_r1"),
        _non_memory_response("generic_greeting", "Hello"),
    ])

    result = _run(runner, source="Hello.")

    assert result.status is ExtractionStatus.SUCCESS_EMPTY
    assert result.candidates == []


def test_permanent_failure_is_cached_and_not_requested_again(tmp_path):
    runner, client = _runner(tmp_path, [
        _response(_candidate("likes pears", "I like pears")),
        _unsupported_repairs("a1_r1"),
        _response(_candidate("likes bananas", "I like bananas")),
    ], attempts=2)

    with pytest.raises(ExtractionFailure) as first:
        _run(runner)
    assert first.value.retryable is False
    assert first.value.cacheable is True
    assert client.call_count == 3

    second_runner, second_client = _runner(tmp_path, [], attempts=2)
    with pytest.raises(ExtractionFailure):
        _run(second_runner)
    assert second_client.call_count == 0


def test_retry_until_complete_reuses_same_policy_permanent_failure(tmp_path):
    runner, client = _runner(tmp_path, [
        _response(_candidate("likes pears", "I like pears")),
        _unsupported_repairs("a1_r1"),
        _response(_candidate("likes bananas", "I like bananas")),
    ], attempts=2)

    with pytest.raises(ExtractionFailure):
        _run(runner)
    assert client.call_count == 3

    retry_runner, retry_client = _runner(tmp_path, [], attempts=2)
    with pytest.raises(ExtractionFailure):
        _run(retry_runner)

    assert retry_client.call_count == 0


def test_internal_malformed_attempts_do_not_trip_shared_circuit_breaker(tmp_path):
    runner, client = _runner(
        tmp_path,
        ["not json", "still not json"],
        attempts=2,
    )
    runner.structural_failure_tracker.failure_limit = 1

    with pytest.raises(ExtractionFailure) as failure:
        _run(runner)

    assert failure.value.reason == "received_unusable_output"
    assert client.call_count == 2
    assert runner.structural_failure_tracker.count("concepts") == 0
    diagnostics = runner.artifact_writer.diagnostics
    assert len(diagnostics) == 1
    assert diagnostics[0]["kind"] == "permanent_failure"


def test_unversioned_cached_empty_is_regenerated_not_accepted(tmp_path):
    runner, client = _runner(tmp_path, [
        _response(_candidate("I like apples", "I like apples")),
    ])
    cache_stage = (
        "concepts:pass_1_user_concepts:"
        f"{EXTRACTION_POLICY_VERSION}:{EXTRACTION_SCHEMA_VERSION}:"
        "max_tokens=4096:temperature=0"
    )
    runner.cache.put(
        "base extraction prompt",
        text='{"concepts": []}',
        date="old",
        prompt_tokens=1,
        completion_tokens=1,
        stage=cache_stage,
    )

    result = _run(runner)

    assert client.call_count == 1
    assert result.status is ExtractionStatus.SUCCESS
    assert result.candidates[0]["content"] == "I like apples"


def test_non_memory_tag_classifies_empty_without_second_call(tmp_path):
    runner, client = _runner(tmp_path, [
        _non_memory_response("generic_greeting", "Hello"),
    ])

    result = _run(runner, source="Hello!")

    assert client.call_count == 1
    assert result.status is ExtractionStatus.SUCCESS_EMPTY
    assert result.candidates == []
    assert result.non_memory_tags == [
        {"tag": "generic_greeting", "evidence": "Hello"}
    ]
    assert result.diagnostics.non_memory_tag_count == 1
    assert result.diagnostics.non_memory_labels == ["generic_greeting"]
    assert runner.artifact_writer.diagnostics == []


def test_non_memory_tag_can_accompany_a_real_concept(tmp_path):
    runner, _client = _runner(tmp_path, [
        _response(
            _candidate("likes apples", "I like apples"),
            non_memory_tags=[{
                "tag": "generic_greeting",
                "evidence": "Hello",
            }],
        ),
    ])

    result = _run(runner, source="Hello. I like apples.")

    assert result.status is ExtractionStatus.SUCCESS
    assert result.candidates[0]["content"] == "likes apples"
    assert result.non_memory_tags == [
        {"tag": "generic_greeting", "evidence": "Hello"}
    ]


def test_non_memory_tag_evidence_must_come_from_current_source(tmp_path):
    runner, client = _runner(tmp_path, [
        _non_memory_response("generic_greeting", "Hello"),
    ], attempts=1)

    with pytest.raises(ExtractionFailure):
        _run(runner, source="Goodbye.")

    assert client.call_count == 1


def test_bare_empty_is_retried_and_recovers_source_specific_memory(tmp_path):
    source = (
        "You're doing something amazing by adopting those children. "
        "You'll be an awesome mom."
    )
    runner, client = _runner(tmp_path, [
        _response(),
        _response(
            _candidate(
                "believes the adoptive parent will be an awesome mom",
                "You'll be an awesome mom",
                concept_type="fact",
            )
        ),
    ])

    result = _run(runner, source=source)

    assert client.call_count == 2
    assert result.status is ExtractionStatus.PARTIAL_SUCCESS
    assert result.candidates[0]["content"] == (
        "believes the adoptive parent will be an awesome mom"
    )
    assert result.non_memory_tags == []
    assert result.diagnostics.full_retry_count == 1


def test_bare_empty_cannot_pass_without_retry_budget(tmp_path):
    runner, client = _runner(tmp_path, [_response()], attempts=1)

    with pytest.raises(ExtractionFailure) as error:
        _run(runner)

    assert client.call_count == 1
    assert error.value.reason == "received_unusable_output"


def test_exhausted_structural_extraction_can_preserve_candidate_free_note(tmp_path):
    runner, client = _runner(tmp_path, [_response()], attempts=1)
    runner.fallback_exhausted_extraction_to_empty = True

    result = _run(runner)

    assert client.call_count == 1
    assert result.status is ExtractionStatus.SUCCESS_EMPTY
    assert result.candidates == []
    assert result.diagnostics.recovery_outcome == (
        "received_unusable_output_exhausted_to_empty"
    )
    assert runner.artifact_writer.diagnostics[-1]["kind"] == "recovery"
    assert runner.artifact_writer.diagnostics[-1]["payload"]["events"][-1] == {
        "kind": "exhausted_extraction_to_empty",
        "attempt": 1,
        "reason": "received_unusable_output",
        "preserved_verbatim_note": True,
    }


def test_key_absent_empty_response_is_rejected_not_silently_accepted(tmp_path):
    """Regression test for an unapproved compatibility bypass in
    _concepts_response_validator: `has_non_memory = "non_memory_tags" in data`
    is computed BEFORE the field is normalized in, so a response that omits
    the key entirely (as opposed to test_bare_empty_cannot_pass_without_
    retry_budget's `_response()`-built {"concepts": [], "non_memory_tags": []},
    which has the key present-and-empty) makes `has_non_memory` False, which
    short-circuits the emptiness check and lets the response through as
    SUCCESS_EMPTY. That contradicts the current contract (both arrays cannot
    be empty) and reintroduces a previously-fixed false-empty-ingestion
    problem. This uses a raw JSON string with the key genuinely absent --
    not the _response() helper, which always includes the key.

    Desired behavior (asserted here, currently RED): this response is
    invalid, must be retried, and must fail permanently -- never silently
    resolve to SUCCESS_EMPTY.
    """
    key_absent_empty_response = json.dumps({"concepts": []})
    runner, client = _runner(tmp_path, [key_absent_empty_response], attempts=1)

    with pytest.raises(ExtractionFailure) as error:
        _run(runner)

    assert client.call_count == 1
    assert error.value.reason == "received_unusable_output"


def test_invalid_non_memory_tag_is_retried_until_supported(tmp_path):
    runner, client = _runner(tmp_path, [
        _non_memory_response("unknown", "What do you think?"),
        _non_memory_response(
            "request_or_question_only",
            "What do you think?",
        ),
    ])

    result = _run(runner, source="What do you think?")

    assert client.call_count == 2
    assert result.status is ExtractionStatus.SUCCESS_EMPTY
    assert result.non_memory_tags[0]["tag"] == "request_or_question_only"
    assert result.diagnostics.full_retry_count == 1


def test_grounded_non_memory_label_survives_later_failed_retries(tmp_path):
    source = "Sort the 30 FAQs under 2 categories; for clients and candidates1 / 1"
    invalid_concept = _candidate(
        "sort the FAQs",
        "Sort the 30 FAQs under 2 categories; for clients and candidates",
    )
    runner, client = _runner(tmp_path, [
        _response(
            invalid_concept,
            non_memory_tags=[{
                "tag": "one_off_task_instruction",
                "evidence": source,
            }],
        ),
        _unsupported_repairs("a1_r1"),
        _response(invalid_concept),
        _response(invalid_concept),
    ])

    result = _run(runner, source=source)

    assert client.call_count == 4
    assert result.status is ExtractionStatus.SUCCESS_EMPTY
    assert result.non_memory_tags == [{
        "tag": "one_off_task_instruction",
        "evidence": source,
    }]
    assert result.diagnostics.recovery_outcome == (
        "grounded_non_memory_classification_preserved"
    )


def test_grounded_non_memory_label_survives_later_structural_failure(tmp_path):
    source = "finish itShare Prompt"
    runner, client = _runner(tmp_path, [
        _response(
            _candidate("finish task", "missing quote"),
            non_memory_tags=[{
                "tag": "one_off_task_instruction",
                "evidence": "finish it",
            }],
        ),
        _unsupported_repairs("a1_r1"),
        _response(),
    ], attempts=2)

    result = _run(runner, source=source)

    assert client.call_count == 3
    assert result.status is ExtractionStatus.SUCCESS_EMPTY
    assert result.non_memory_tags == [{
        "tag": "one_off_task_instruction",
        "evidence": "finish it",
    }]
    assert result.diagnostics.recovery_outcome == (
        "structural_failure_after_grounded_classification"
    )


def test_full_retry_feedback_quotes_rejected_candidate_evidence(tmp_path):
    runner, client = _runner(tmp_path, [
        _response(_candidate("constraint", "you can only choose one answer")),
        _unsupported_repairs("a1_r1"),
        _non_memory_response("request_or_question_only", "What do you think?"),
    ], attempts=2)

    result = _run(runner, source="What do you think?")

    assert result.status is ExtractionStatus.SUCCESS_EMPTY
    retry_prompt = client.calls[2]["prompt"]
    assert '"you can only choose one answer"' in retry_prompt
    assert "evidence_not_found" in retry_prompt
    assert "Do not repeat these quotes" in retry_prompt


def test_full_retry_feedback_quotes_rejected_non_memory_evidence(tmp_path):
    runner, client = _runner(tmp_path, [
        _non_memory_response("generic_greeting", "your intensity"),
        _non_memory_response("generic_greeting", "hello"),
    ], attempts=2)

    result = _run(runner, source="hello")

    assert result.status is ExtractionStatus.SUCCESS_EMPTY
    assert 'rejected evidence="your intensity"' in client.calls[1]["prompt"]


def test_invalid_non_memory_label_preserves_grounded_concept(tmp_path):
    runner, client = _runner(tmp_path, [
        _response(
            _candidate("likes apples", "I like apples"),
            non_memory_tags=[{
                "tag": "generic_greeting",
                "evidence": "Goodbye",
            }],
        ),
    ])

    result = _run(runner, source="I like apples")

    assert client.call_count == 1
    assert result.status is ExtractionStatus.PARTIAL_SUCCESS
    assert result.candidates[0]["content"] == "likes apples"
    assert result.non_memory_tags == []
    assert result.diagnostics.non_memory_rejected_count == 1


def test_grounded_non_memory_label_supersedes_concept_on_exact_span(tmp_path):
    source = "she ____ always_____ to bring her books."
    runner, client = _runner(tmp_path, [
        _response(
            _candidate(
                "fill in the sentence blanks",
                "she _____ always_____ to bring her books.",
            ),
            non_memory_tags=[{
                "tag": "request_or_question_only",
                "evidence": "she _____ always_____ to bring her books.",
            }],
        ),
    ])

    result = _run(runner, source=source)

    assert client.call_count == 1
    assert result.status is ExtractionStatus.SUCCESS_EMPTY
    assert result.candidates == []
    assert result.non_memory_tags == [{
        "tag": "request_or_question_only",
        "evidence": source,
    }]
    assert result.diagnostics.recovery_outcome == (
        "exact_span_non_memory_authority"
    )


def test_non_memory_authority_preserves_concepts_on_other_spans(tmp_path):
    source = "What is Paris? I live in Paris."
    runner, client = _runner(tmp_path, [
        _response(
            _candidate("lives in Paris", "I live in Paris."),
            non_memory_tags=[{
                "tag": "request_or_question_only",
                "evidence": "What is Paris?",
            }],
        ),
    ])

    result = _run(runner, source=source)

    assert client.call_count == 1
    assert result.status is ExtractionStatus.SUCCESS
    assert [item["content"] for item in result.candidates] == [
        "lives in Paris"
    ]
    assert result.non_memory_tags == [{
        "tag": "request_or_question_only",
        "evidence": "What is Paris?",
    }]


def test_cache_reuses_only_explicit_legacy_policy_pairs():
    source_hash = hashlib.sha256(b"source").hexdigest()
    envelope = {
        "concepts": [{"content": "kept"}],
        "non_memory_tags": [],
        "_extraction": {
            "policy_version": EXTRACTION_POLICY_VERSION,
            "schema_version": EXTRACTION_SCHEMA_VERSION,
            "source_hash": source_hash,
            "status": ExtractionStatus.SUCCESS.value,
            "evidence_matcher_version": "unknown_future_matcher",
            "repair_policy_version": "unknown_future_repair",
            "diagnostics": {},
        },
    }
    assert _result_from_cached_envelope(
        envelope, pass_identity="pass_1_user_concepts", source_hash=source_hash
    ) is None

    envelope["_extraction"].update({
        "evidence_matcher_version": "evidence_match_v5",
        "repair_policy_version": "pass12_repair_v5",
    })
    assert _result_from_cached_envelope(
        envelope, pass_identity="pass_1_user_concepts", source_hash=source_hash
    ) is not None

    envelope["_extraction"].update({
        "evidence_matcher_version": "evidence_match_v6",
        "repair_policy_version": "pass12_repair_v7",
    })
    assert _result_from_cached_envelope(
        envelope, pass_identity="pass_1_user_concepts", source_hash=source_hash
    ) is not None

    envelope["_extraction"].update({
        "evidence_matcher_version": "evidence_match_v6",
        "repair_policy_version": "pass12_repair_v8",
    })
    assert _result_from_cached_envelope(
        envelope, pass_identity="pass_1_user_concepts", source_hash=source_hash
    ) is not None

    envelope["non_memory_tags"] = [{
        "tag": "request_or_question_only",
        "evidence": "same span",
    }]
    envelope["concepts"][0]["evidence"] = "same span"
    assert _result_from_cached_envelope(
        envelope, pass_identity="pass_1_user_concepts", source_hash=source_hash
    ) is None

    envelope["_extraction"]["status"] = ExtractionStatus.SUCCESS_EMPTY.value
    envelope["concepts"] = []
    assert _result_from_cached_envelope(
        envelope, pass_identity="pass_1_user_concepts", source_hash=source_hash
    ) is not None
    envelope["_extraction"]["status"] = ExtractionStatus.SUCCESS.value
    envelope["concepts"] = [{"content": "kept"}]
    envelope["non_memory_tags"] = []

    envelope["_extraction"]["status"] = ExtractionStatus.PARTIAL_SUCCESS.value
    assert _result_from_cached_envelope(
        envelope, pass_identity="pass_1_user_concepts", source_hash=source_hash
    ) is None
    envelope["_extraction"]["status"] = ExtractionStatus.SUCCESS.value

    envelope["_extraction"].update({
        "evidence_matcher_version": "evidence_match_v4",
        "repair_policy_version": "pass12_repair_v5",
    })
    assert _result_from_cached_envelope(
        envelope, pass_identity="pass_1_user_concepts", source_hash=source_hash
    ) is None

    envelope["_extraction"].update({
        "evidence_matcher_version": "evidence_match_v3",
        "repair_policy_version": "pass12_repair_v4",
    })
    assert _result_from_cached_envelope(
        envelope, pass_identity="pass_1_user_concepts", source_hash=source_hash
    ) is not None


def test_old_policy_permanent_failure_gets_one_fresh_policy_budget(tmp_path):
    runner, client = _runner(tmp_path, [
        _response(_candidate("I like apples", "I like apples")),
    ])
    source = "I like apples and tea."
    source_hash = hashlib.sha256(source.encode("utf-8")).hexdigest()
    cache_stage = (
        "concepts:pass_1_user_concepts:"
        f"{EXTRACTION_POLICY_VERSION}:{EXTRACTION_SCHEMA_VERSION}:"
        "max_tokens=4096:temperature=0"
    )
    runner.cache.put(
        "base extraction prompt",
        text=json.dumps({
            "concepts": [],
            "non_memory_tags": [],
            "_extraction": {
                "status": ExtractionStatus.PERMANENT_FAILURE.value,
                "policy_version": EXTRACTION_POLICY_VERSION,
                "schema_version": EXTRACTION_SCHEMA_VERSION,
                "evidence_matcher_version": EVIDENCE_MATCHER_VERSION,
                "repair_policy_version": "pass12_repair_v5",
                "source_hash": source_hash,
                "reason": "zero_usable_candidates_after_validation",
                "attempts": 3,
                "diagnostics": {},
            },
        }),
        date="old",
        prompt_tokens=1,
        completion_tokens=1,
        stage=cache_stage,
    )

    result = _run(runner, source=source)

    assert client.call_count == 1
    assert result.status is ExtractionStatus.SUCCESS

    resumed_runner, resumed_client = _runner(tmp_path, [])
    resumed = _run(resumed_runner, source=source)
    assert resumed.cached is True
    assert resumed_client.call_count == 0


def test_cached_non_memory_rejection_count_survives_reload():
    source_hash = hashlib.sha256(b"source").hexdigest()
    envelope = {
        "concepts": [{"content": "kept"}],
        "non_memory_tags": [],
        "_extraction": {
            "policy_version": EXTRACTION_POLICY_VERSION,
            "schema_version": EXTRACTION_SCHEMA_VERSION,
            "source_hash": source_hash,
            "status": ExtractionStatus.SUCCESS.value,
            "evidence_matcher_version": EVIDENCE_MATCHER_VERSION,
            "repair_policy_version": REPAIR_POLICY_VERSION,
            "diagnostics": {"non_memory_rejected_count": 7},
        },
    }
    result = _result_from_cached_envelope(
        envelope, pass_identity="pass_1_user_concepts", source_hash=source_hash
    )
    assert result is not None
    assert result.diagnostics.non_memory_rejected_count == 7


def test_cached_non_memory_assessment_details_survive_reload():
    source_hash = hashlib.sha256(b"source").hexdigest()
    envelope = {
        "concepts": [{"content": "kept"}],
        "non_memory_tags": [],
        "_extraction": {
            "policy_version": EXTRACTION_POLICY_VERSION,
            "schema_version": EXTRACTION_SCHEMA_VERSION,
            "source_hash": source_hash,
            "status": ExtractionStatus.SUCCESS.value,
            "evidence_matcher_version": EVIDENCE_MATCHER_VERSION,
            "repair_policy_version": REPAIR_POLICY_VERSION,
            "diagnostics": {
                "non_memory_rejected_count": 1,
                "non_memory_assessments": [{
                    "raw_index": 0,
                    "extraction_attempt": 2,
                    "tag": "generic_greeting",
                    "evidence": "your intensity",
                    "reason": "non_memory_evidence_not_found",
                    "evidence_status": "not_found",
                    "canonical_evidence": "",
                    "normalizations": [],
                }],
            },
        },
    }

    result = _result_from_cached_envelope(
        envelope, pass_identity="pass_1_user_concepts", source_hash=source_hash
    )

    assert result is not None
    assessment = result.diagnostics.non_memory_assessments[0]
    assert assessment.extraction_attempt == 2
    assert assessment.evidence == "your intensity"
    assert assessment.reason == "non_memory_evidence_not_found"
    assert assessment.evidence_match.status is EvidenceStatus.NOT_FOUND


def test_structural_failure_is_included_in_next_full_retry_prompt(tmp_path):
    runner, client = _runner(tmp_path, [
        _response(),
        _response(_candidate("likes apples", "I like apples")),
    ], attempts=2)

    result = _run(runner, source="I like apples")

    assert result.status is ExtractionStatus.PARTIAL_SUCCESS
    assert client.call_count == 2
    assert "failed structural validation" in client.calls[1]["prompt"]


def test_clean_success_does_not_create_detailed_diagnostic_artifact(tmp_path):
    runner, _client = _runner(tmp_path, [
        _response(_candidate("I like apples", "I like apples")),
    ])

    result = _run(runner)

    assert result.status is ExtractionStatus.SUCCESS
    assert runner.artifact_writer.diagnostics == []


def test_all_missing_types_get_one_frozen_type_only_repair(tmp_path):
    runner, client = _runner(tmp_path, [
        json.dumps({
            "concepts": [{
                "category": "what",
                "content": "I like apples",
                "evidence": "I like apples",
            }],
        }),
        json.dumps({
            "types": [{"repair_id": "a1_r1", "type": "preference"}],
        }),
    ])

    result = _run(runner)

    assert client.call_count == 2
    assert result.candidates[0]["type"] == "preference"
    assert result.candidates[0]["content"] == "I like apples"
    assert result.candidates[0]["evidence"] == "I like apples"


def test_classification_repair_ids_are_unique_across_full_retries(tmp_path):
    runner, client = _runner(tmp_path, [
        json.dumps({
            "concepts": [
                {
                    "category": "what",
                    "content": "I like apples",
                    "evidence": "I like apples",
                },
                _candidate("likes grapes", "I like grapes"),
                _candidate("likes pears", "I like pears"),
            ],
        }),
        _unsupported_repairs("a1_r3"),
        json.dumps({
            "concepts": [{
                "category": "what",
                "content": "tea",
                "evidence": "tea",
            }],
        }),
        json.dumps({
            "types": [
                {"repair_id": "a1_r1", "type": "preference"},
                {"repair_id": "a2_r1", "type": "fact"},
            ],
        }),
    ])

    result = _run(runner)

    assert client.call_count == 4
    assert [candidate["type"] for candidate in result.candidates] == [
        "preference",
        "fact",
    ]
    repair_prompt = client.calls[-1]["prompt"]
    assert '"repair_id": "a1_r1"' in repair_prompt
    assert '"repair_id": "a2_r1"' in repair_prompt


def test_all_missing_categories_get_one_frozen_category_only_repair(tmp_path):
    runner, client = _runner(tmp_path, [
        json.dumps({
            "concepts": [{
                "type": "preference",
                "content": "I like apples",
                "evidence": "I like apples",
            }],
        }),
        json.dumps({
            "categories": [{"repair_id": "a1_r1", "category": "what"}],
        }),
    ])

    result = _run(runner)

    assert client.call_count == 2
    assert result.candidates[0]["category"] == "what"
    assert result.candidates[0]["type"] == "preference"


def test_isolated_missing_category_triggers_targeted_category_repair(tmp_path):
    runner, client = _runner(tmp_path, [
        json.dumps({
            "concepts": [
                {
                    "type": "fact",
                    "category": "what",
                    "content": "I like apples",
                    "evidence": "I like apples",
                },
                {
                    "type": "fact",
                    "content": "tea",
                    "evidence": "tea",
                },
            ],
        }),
        json.dumps({
            "categories": [{"repair_id": "a1_r2", "category": "what"}],
        }),
    ])

    result = _run(runner)

    assert client.call_count == 2
    assert [candidate["category"] for candidate in result.candidates] == [
        "what",
        "what",
    ]
    repair_prompt = client.calls[-1]["prompt"]
    assert '"repair_id": "a1_r2"' in repair_prompt
    assert '"repair_id": "a1_r1"' not in repair_prompt




def test_cap_is_applied_after_preserved_then_retry_candidates_are_merged(tmp_path):
    source = "one two three four five"
    runner, _client = _runner(tmp_path, [
        _response(
            _candidate("one", "one"),
            _candidate("two", "two"),
            _candidate("bad a", "missing a"),
            _candidate("bad b", "missing b"),
            _candidate("bad c", "missing c"),
        ),
        _unsupported_repairs("a1_r3", "a1_r4", "a1_r5"),
        _response(
            _candidate("three", "three"),
            _candidate("four", "four"),
            _candidate("five", "five"),
        ),
    ])

    result = run_grounded_extraction(
        runner,
        pass_identity="pass_2_assistant_concepts",
        prompt="cap prompt",
        current_source=source,
        wrong_speaker_source="",
        allowed_types={"fact", "other"},
        max_concepts=3,
        log_fn=lambda _message: None,
    )

    assert [item["content"] for item in result.candidates] == [
        "one",
        "two",
        "three",
    ]
