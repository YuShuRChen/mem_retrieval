import json

import pytest

from src.methods.tag_graph.ingestion.cache import CasePromptCache
from src.llm.errors import LLMTimeoutError
from src.methods.tag_graph.ingestion.circuit_breaker import StructuralFailureTracker
from src.methods.tag_graph.ingestion.extraction import run_grounded_extraction
from src.methods.tag_graph.ingestion.extraction_contracts import (
    EXTRACTION_POLICY_VERSION,
    EXTRACTION_SCHEMA_VERSION,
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


def _runner(tmp_path, responses, *, attempts=3, retry_permanent_failures=False):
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
        retry_permanent_extraction_failures=retry_permanent_failures,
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


def _run(runner, source="I like apples and tea."):
    return run_grounded_extraction(
        runner,
        pass_identity="pass_1_user_concepts",
        prompt="base extraction prompt",
        current_source=source,
        previous_context="I like grapes.",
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
        _response(
            _candidate("I like apples", "I like apples"),
            _candidate("tea", "tea"),
        ),
    ])

    result = _run(runner)

    assert client.call_count == 2
    assert [item["content"] for item in result.candidates] == [
        "I like apples",
        "tea",
    ]
    assert result.status is ExtractionStatus.PARTIAL_SUCCESS
    assert result.diagnostics.full_retry_count == 1
    assert len(runner.artifact_writer.diagnostics) == 1
    assert runner.artifact_writer.diagnostics[0]["kind"] == "recovery"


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
        _non_memory_response("generic_greeting", "Hello"),
    ])

    result = _run(runner, source="Hello.")

    assert result.status is ExtractionStatus.SUCCESS_EMPTY
    assert result.candidates == []


def test_permanent_failure_is_cached_and_not_requested_again(tmp_path):
    runner, client = _runner(tmp_path, [
        _response(_candidate("likes pears", "I like pears")),
        _response(_candidate("likes bananas", "I like bananas")),
    ], attempts=2)

    with pytest.raises(ExtractionFailure) as first:
        _run(runner)
    assert first.value.retryable is False
    assert first.value.cacheable is True
    assert client.call_count == 2

    second_runner, second_client = _runner(tmp_path, [], attempts=2)
    with pytest.raises(ExtractionFailure):
        _run(second_runner)
    assert second_client.call_count == 0


def test_retry_until_complete_regenerates_a_cached_permanent_failure(tmp_path):
    runner, client = _runner(tmp_path, [
        _response(_candidate("likes pears", "I like pears")),
        _response(_candidate("likes bananas", "I like bananas")),
    ], attempts=2)

    with pytest.raises(ExtractionFailure):
        _run(runner)
    assert client.call_count == 2

    retry_runner, retry_client = _runner(
        tmp_path,
        [_response(_candidate("I like apples", "I like apples"))],
        attempts=2,
        retry_permanent_failures=True,
    )
    result = _run(retry_runner)

    assert retry_client.call_count == 1
    assert [candidate["content"] for candidate in result.candidates] == [
        "I like apples"
    ]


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

    assert client.call_count == 3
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
