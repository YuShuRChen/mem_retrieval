from pathlib import Path

import tiktoken

from src.benchmarks.contracts import RetrievedNote
from src.evaluations.tag_graph.retrieval.experiments.answer_ranked import (
    _load_cache,
    _merge_seed_caches,
    _pack_notes,
    _stable_sample_order,
    _usage_record_id,
    parse_args,
)


def _note(filename: str, text: str):
    return RetrievedNote(
        filename=filename,
        path=Path(filename),
        rank=1,
        score=0.0,
        text=text,
    )


def test_pack_notes_budgets_reader_body_and_keeps_notes_whole():
    encoding = tiktoken.get_encoding("o200k_base")
    notes = (
        _note("one.md", "#who:user #what:ignored\nfirst body"),
        _note("large.md", "#what:ignored\n" + "large " * 20),
        _note("three.md", "#when:ignored\nthird body"),
    )
    body_cost = len(encoding.encode("first body", disallowed_special=()))
    third_cost = len(encoding.encode("third body", disallowed_special=()))

    packed, used = _pack_notes(
        notes,
        encoding=encoding,
        token_budget=body_cost + third_cost,
    )

    assert [note.filename for note in packed] == ["one.md", "three.md"]
    assert [note.text for note in packed] == ["first body", "third body"]
    assert used == body_cost + third_cost


def test_pack_notes_honors_note_ceiling():
    encoding = tiktoken.get_encoding("o200k_base")
    notes = tuple(_note(f"{index}.md", f"body {index}") for index in range(3))

    packed, _ = _pack_notes(
        notes,
        encoding=encoding,
        token_budget=100,
        max_notes=2,
    )

    assert [note.filename for note in packed] == ["0.md", "1.md"]


def test_stable_sample_order_is_independent_of_source_order():
    rows = [
        {"benchmark": "longmemeval_s_cleaned", "query_id": "b"},
        {"benchmark": "longmemeval_s_cleaned", "query_id": "a"},
        {"benchmark": "longmemeval_s_cleaned", "query_id": "c"},
    ]

    expected = _stable_sample_order(rows)

    assert _stable_sample_order(list(reversed(rows))) == expected
    assert {row["query_id"] for row in expected} == {"a", "b", "c"}


def test_parse_args_accepts_held_out_evaluable_selection(tmp_path):
    args = parse_args([
        "--ranking",
        str(tmp_path / "ranking.csv"),
        "--output-dir",
        str(tmp_path / "answers"),
        "--evaluation-split",
        "evaluation",
        "--evaluable-only",
    ])

    assert args.evaluation_split == "evaluation"
    assert args.evaluable_only is True


def test_merge_seed_caches_makes_destination_self_contained(tmp_path):
    destination = tmp_path / "destination.jsonl"
    seed = tmp_path / "seed.jsonl"
    destination.write_text('{"key":"existing","response":"old"}\n')
    seed.write_text(
        '{"key":"existing","response":"ignored"}\n'
        '{"key":"seeded","response":"reused"}\n'
    )
    cache = _load_cache(destination)

    added = _merge_seed_caches(
        cache_path=destination,
        cache=cache,
        seed_paths=[seed],
    )

    assert added == 1
    assert cache["existing"]["response"] == "old"
    assert cache["seeded"]["response"] == "reused"
    assert len(destination.read_text().splitlines()) == 2


def test_parse_args_accepts_repeatable_seed_response_cache(tmp_path):
    args = parse_args([
        "--ranking",
        str(tmp_path / "ranking.csv"),
        "--output-dir",
        str(tmp_path / "answers"),
        "--seed-response-cache",
        str(tmp_path / "one.jsonl"),
        "--seed-response-cache",
        str(tmp_path / "two.jsonl"),
    ])

    assert args.seed_response_cache == [
        tmp_path / "one.jsonl",
        tmp_path / "two.jsonl",
    ]


def test_usage_record_id_distinguishes_separately_billed_identical_prompts():
    first = {
        "key": "same-prompt",
        "response_date": "2026-11-10T01:00:00+00:00",
        "prompt_tokens": 100,
        "completion_tokens": 10,
        "response": "same answer",
    }
    copied = dict(first)
    called_again = dict(first, response_date="2026-11-10T02:00:00+00:00")

    assert _usage_record_id(first) == _usage_record_id(copied)
    assert _usage_record_id(first) != _usage_record_id(called_again)


def test_usage_record_id_prefers_explicit_api_response_identity():
    assert _usage_record_id({"usage_record_id": "request-123"}) == "request-123"
