from src.evaluations.tag_graph.retrieval.experiments.filter_compactness_sweep import (
    _select,
)


def _summary(condition: str, every: float, candidate_fraction: float) -> dict:
    return {
        "scope": "development",
        "benchmark": "locomo",
        "condition": condition,
        "evaluable_queries": 2,
        "every_gold_retained": every,
        "any_gold_retained": every,
        "mean_candidate_fraction": candidate_fraction,
        "mean_candidate_notes": candidate_fraction * 100,
    }


def _rows(condition: str, values: tuple[bool, bool]) -> list[dict]:
    return [
        {
            "evaluation_split": "development",
            "benchmark": "locomo",
            "split": "all",
            "case_id": "case-1",
            "query_id": f"query-{index}",
            "condition": condition,
            "evaluable": True,
            "every_gold_retained": value,
        }
        for index, value in enumerate(values)
    ]


def test_selection_rejects_aggregate_tie_that_loses_a_baseline_query() -> None:
    summary = [
        _summary("current_level15_lexical_gated5w", 0.5, 0.8),
        _summary("unsafe_swap", 0.5, 0.1),
        _summary("safe_compact", 0.5, 0.4),
    ]
    rows = [
        *_rows("current_level15_lexical_gated5w", (True, False)),
        *_rows("unsafe_swap", (False, True)),
        *_rows("safe_compact", (True, False)),
    ]

    selected = _select(summary, rows)

    assert selected["condition"] == "safe_compact"
    unsafe = next(
        row for row in selected["candidates"] if row["condition"] == "unsafe_swap"
    )
    assert unsafe["all_gold_queries_lost_vs_current"] == 1
    assert unsafe["meets_current_every_gold_on_each_exact_benchmark"] is False
