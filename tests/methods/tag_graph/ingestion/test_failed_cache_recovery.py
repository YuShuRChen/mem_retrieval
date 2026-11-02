"""Bounded failed-stage refresh across cooldowns, outages and restarts."""

import json
from dataclasses import replace

import pytest

from src.llm.errors import LLMTimeoutError
from src.methods.tag_graph.ingestion.errors import GroupResolutionValidationError
from src.methods.tag_graph.ingestion.extraction_contracts import ExtractionFailure, ExtractionStatus
from src.methods.tag_graph.ingestion.failure_policy import classify_case_failure
from src.ingestion.contracts import FailureDisposition
from src.methods.tag_graph.ingestion.group_resolution import validate_group_resolution_response
from src.methods.tag_graph.ingestion.tag_grouping import (
    ExistingGroupAlternative, ProposedExistingMatch, build_tag_resolution_groups,
    compute_group_key,
)
from tests.methods.tag_graph.ingestion.test_extraction_runtime import (
    _candidate, _response, _run, _runner,
)


def _retry_runner(tmp_path, responses, clock):
    runner, client = _runner(tmp_path, responses, attempts=1)
    runner.retry_extraction_failures = True
    runner.clock_fn = lambda: clock[0]
    return runner, client


def _envelope(runner):
    cached = next(path for path in runner.cache.case_dir.glob("*.json") if len(path.stem) == 40)
    return json.loads(json.loads(cached.read_text())["text"])


def _seed_failure(tmp_path, clock):
    runner, client = _retry_runner(tmp_path, ["not json"], clock)
    with pytest.raises(ExtractionFailure) as raised:
        _run(runner)
    assert not raised.value.cached
    assert client.call_count == 1
    return runner


def test_cooldown_replays_make_no_calls_then_success_is_reused(tmp_path):
    clock = [1000.0]
    first = _seed_failure(tmp_path, clock)
    assert _envelope(first)["_extraction"]["failure_recovery"]["completed_fresh_rounds"] == 0
    waiting, no_calls = _retry_runner(tmp_path, [], clock)
    with pytest.raises(ExtractionFailure) as raised:
        _run(waiting)
    assert raised.value.cached
    assert raised.value.retry_failure_kind == "cached_output"
    assert raised.value.retry_after_seconds == 120
    assert no_calls.call_count == 0

    clock[0] += 120
    fresh, client = _retry_runner(tmp_path, [_response(_candidate("likes apples", "I like apples"))], clock)
    result = _run(fresh)
    assert result.status is ExtractionStatus.SUCCESS and not result.cached
    assert client.call_count == 1
    state = _envelope(fresh)["_extraction"]["failure_recovery"]
    assert state["completed_fresh_rounds"] == 1
    assert state["previous_failures"][0]["reason"] == "received_unusable_output"
    assert not state["pending_round"]
    resumed, client = _retry_runner(tmp_path, [], clock)
    assert _run(resumed).cached
    assert client.call_count == 0


def test_old_failure_without_recovery_metadata_receives_fresh_round(tmp_path):
    old, _ = _runner(tmp_path, ["not json"], attempts=1)
    with pytest.raises(ExtractionFailure):
        _run(old)
    assert "failure_recovery" not in _envelope(old)["_extraction"]
    new, client = _retry_runner(tmp_path, [_response(_candidate("likes apples", "I like apples"))], [1000.0])
    assert _run(new).status is ExtractionStatus.SUCCESS
    assert client.call_count == 1


def test_two_fresh_round_limit_survives_restarts(tmp_path):
    clock = [1000.0]
    _seed_failure(tmp_path, clock)
    for round_number in (1, 2):
        clock[0] += 120
        runner, client = _retry_runner(tmp_path, ["not json"], clock)
        with pytest.raises(ExtractionFailure) as raised:
            _run(runner)
        assert client.call_count == 1
        assert not raised.value.cached
        assert raised.value.fresh_recovery_rounds == round_number
        assert raised.value.recovery_exhausted == (round_number == 2)
    state = _envelope(runner)["_extraction"]["failure_recovery"]
    assert state["completed_fresh_rounds"] == len(state["previous_failures"]) == 2
    clock[0] += 10000
    resumed, client = _retry_runner(tmp_path, [], clock)
    with pytest.raises(ExtractionFailure) as raised:
        _run(resumed)
    assert raised.value.cached and raised.value.recovery_exhausted
    assert classify_case_failure(raised.value, retry_extraction_failures=True) is FailureDisposition.TERMINAL_CASE
    assert client.call_count == 0


def test_provider_outage_keeps_pending_round_without_consuming_budget(tmp_path):
    clock = [1000.0]
    _seed_failure(tmp_path, clock)
    clock[0] += 120
    interrupted, client = _retry_runner(tmp_path, [LLMTimeoutError("provider timeout")], clock)
    with pytest.raises(LLMTimeoutError):
        _run(interrupted)
    state = _envelope(interrupted)["_extraction"]["failure_recovery"]
    assert client.call_count == 1
    assert state["pending_round"] and state["completed_fresh_rounds"] == 0
    clock[0] += 120
    resumed, client = _retry_runner(tmp_path, [_response(_candidate("likes apples", "I like apples"))], clock)
    assert _run(resumed).status is ExtractionStatus.SUCCESS
    state = _envelope(resumed)["_extraction"]["failure_recovery"]
    assert state["completed_fresh_rounds"] == len(state["previous_failures"]) == 1


def test_failed_reservation_write_stops_before_a_fresh_provider_call(tmp_path):
    clock = [1000.0]
    _seed_failure(tmp_path, clock)
    clock[0] += 120
    runner, client = _retry_runner(tmp_path, [], clock)
    def cannot_write(*args, **kwargs):
        raise OSError("disk full")
    runner.cache.put = cannot_write
    with pytest.raises(OSError, match="disk full"):
        _run(runner)
    assert client.call_count == 0
    assert not _envelope(runner)["_extraction"]["failure_recovery"]["pending_round"]


def _proposed():
    return [{
        "candidate_id": "u1", "candidate_content": "automation workflows",
        "candidate_type": "topic", "category": "what", "tag": "topic/automation_workflows",
    }]


def _legacy_root_group(proposed):
    group = build_tag_resolution_groups(proposed_mappings=proposed, current_tags=[])[0]
    group = replace(group, deterministic_outcome=None, existing_alternatives=(
        ExistingGroupAlternative("automation_workflow", (
            ProposedExistingMatch(proposed[0]["tag"], 8000, ("shared_leaf",)),
        )),
    ))
    return replace(group, group_key=compute_group_key(group, proposed))


def test_ontology_headings_are_not_offered_as_final_reuse_paths():
    groups = build_tag_resolution_groups(proposed_mappings=_proposed(), current_tags=["automation_workflow"])
    assert not groups[0].existing_alternatives
    assert groups[0].deterministic_outcome == "isolated_new"


def test_legacy_root_only_cache_is_rejected_and_replaced_before_persistence(tmp_path):
    proposed = _proposed()
    group = _legacy_root_group(proposed)
    bad = {"resolutions": [{
        "candidate_ids": ["u1"], "decision": "reuse_existing", "tag": "automation_workflow",
        "reason": "same automation workflow topic",
    }]}
    good = {"resolutions": [{
        "candidate_ids": ["u1"], "decision": "retain_proposed", "tag": proposed[0]["tag"],
        "reason": "preserve the complete supplied topic path",
    }]}
    runner, client = _runner(tmp_path, [json.dumps(good)])
    runner.cache.put("pass4 prompt", text=json.dumps(bad), date=None,
                     prompt_tokens=None, completion_tokens=None, stage="pruning_group")
    def validator(data, soft=False):
        return validate_group_resolution_response(data, group=group, proposed_mappings=proposed)
    with pytest.raises(GroupResolutionValidationError, match="broad parent"):
        validator(bad)
    result = runner.run(stage="pruning", cache_stage="pruning_group", prompt="pass4 prompt",
                        expected_keys="resolutions", validator=validator)
    assert not result.cached and client.call_count == 1
    assert result.parsed == good
    assert json.loads(runner.cache.get("pass4 prompt", stage="pruning_group").text) == good
