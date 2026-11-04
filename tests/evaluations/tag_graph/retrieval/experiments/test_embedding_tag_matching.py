from src.evaluations.tag_graph.retrieval.experiments.embedding_tag_matching import (
    select_configuration,
    select_configurations,
)


def test_selection_keeps_near_best_every_gold_then_minimizes_candidates() -> None:
    rows = []
    for benchmark in ("atant", "locomo"):
        rows.extend(
            [
                {
                    "scope": "development",
                    "benchmark": benchmark,
                    "configuration": "lexical_union_dense_full_path",
                    "similarity_threshold": 0.30,
                    "any_exact_evidence_note_reachable": 1.0,
                    "all_exact_evidence_notes_reachable": 0.99,
                    "mean_exact_evidence_note_recall": 0.995,
                    "mean_candidate_fraction": 0.80,
                },
                {
                    "scope": "development",
                    "benchmark": benchmark,
                    "configuration": "lexical_union_dense_full_path",
                    "similarity_threshold": 0.40,
                    "any_exact_evidence_note_reachable": 0.996,
                    "all_exact_evidence_notes_reachable": 0.986,
                    "mean_exact_evidence_note_recall": 0.99,
                    "mean_candidate_fraction": 0.40,
                },
            ]
        )

    selected, candidates = select_configuration(rows)

    assert selected["similarity_threshold"] == 0.40
    assert sum(bool(row["selected"]) for row in candidates) == 1
    assert all(
        "within_0_5_points_of_each_benchmark_best_every" in row
        for row in candidates
    )


def test_selection_compares_dense_only_with_lexical_union() -> None:
    rows = []
    for benchmark in ("atant", "locomo"):
        rows.extend(
            [
                {
                    "scope": "development",
                    "benchmark": benchmark,
                    "configuration": "dense_full_path",
                    "similarity_threshold": 0.20,
                    "any_exact_evidence_note_reachable": 1.0,
                    "all_exact_evidence_notes_reachable": 1.0,
                    "mean_exact_evidence_note_recall": 1.0,
                    "mean_candidate_fraction": 0.30,
                },
                {
                    "scope": "development",
                    "benchmark": benchmark,
                    "configuration": "lexical_union_dense_full_path",
                    "similarity_threshold": 0.20,
                    "any_exact_evidence_note_reachable": 1.0,
                    "all_exact_evidence_notes_reachable": 1.0,
                    "mean_exact_evidence_note_recall": 1.0,
                    "mean_candidate_fraction": 0.40,
                },
            ]
        )

    selected, _ = select_configuration(rows)

    assert selected["configuration"] == "dense_full_path"


def test_selection_preserves_any_and_every_objectives() -> None:
    rows = []
    for benchmark in ("atant", "locomo"):
        rows.extend(
            [
                {
                    "scope": "development",
                    "benchmark": benchmark,
                    "configuration": "dense_full_path",
                    "similarity_threshold": 0.30,
                    "any_exact_evidence_note_reachable": 1.0,
                    "all_exact_evidence_notes_reachable": 0.97,
                    "mean_exact_evidence_note_recall": 0.98,
                    "mean_candidate_fraction": 0.30,
                },
                {
                    "scope": "development",
                    "benchmark": benchmark,
                    "configuration": "dense_level_max",
                    "similarity_threshold": 0.10,
                    "any_exact_evidence_note_reachable": 1.0,
                    "all_exact_evidence_notes_reachable": 1.0,
                    "mean_exact_evidence_note_recall": 1.0,
                    "mean_candidate_fraction": 0.80,
                },
            ]
        )

    selections, candidates = select_configurations(rows)

    assert selections["any"]["configuration"] == "dense_full_path"
    assert selections["every"]["configuration"] == "dense_level_max"
    assert sum(bool(row["selected_any"]) for row in candidates) == 1
    assert sum(bool(row["selected_every"]) for row in candidates) == 1
