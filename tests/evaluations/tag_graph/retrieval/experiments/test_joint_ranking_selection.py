from src.evaluations.tag_graph.retrieval.experiments.joint_ranking_selection import (
    joint_rows,
    selection_key,
)


def _row(reachable: float, mean_last: float, every12: float) -> dict[str, str]:
    return {
        "macro_all_gold_reachable": str(reachable),
        "macro_mean_notes_to_all_gold": str(mean_last),
        "macro_multi_gold_mean_notes_to_all_gold": str(mean_last * 2),
        "macro_note_every_gold_at_4": "0.5",
        "macro_note_every_gold_at_8": "0.7",
        "macro_note_every_gold_at_12": str(every12),
        "macro_note_mrr_at_20": "0.8",
    }


def test_joint_selection_prefers_worst_model_final_gold_rank() -> None:
    rows = joint_rows({
        "qwen": {
            "stable": _row(1.0, 10.0, .8),
            "uneven": _row(1.0, 8.0, .9),
        },
        "gemma": {
            "stable": _row(1.0, 11.0, .8),
            "uneven": _row(1.0, 14.0, .9),
        },
    })

    selected = max(rows, key=selection_key)

    assert selected["condition"] == "stable"
    assert selected["worst_model_mean_notes_to_all_gold"] == 11.0
