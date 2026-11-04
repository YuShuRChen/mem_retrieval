from pathlib import Path

from src.evaluations.tag_graph.retrieval.experiments import query_to_tag_matching
from src.evaluations.tag_graph.retrieval.experiments import source_coverage


def test_public_runner_invokes_all_sweeps_and_report(monkeypatch, tmp_path: Path) -> None:
    calls: list[tuple[str, list[str]]] = []
    monkeypatch.setattr(
        query_to_tag_matching.query_normalization,
        "main",
        lambda argv: calls.append(("normalization", argv)),
    )
    monkeypatch.setattr(
        query_to_tag_matching.tag_matching,
        "main",
        lambda argv: calls.append(("tag_matching", argv)),
    )
    monkeypatch.setattr(
        query_to_tag_matching.embedding_tag_matching,
        "main",
        lambda argv: calls.append(("embedding", argv)),
    )
    monkeypatch.setattr(
        query_to_tag_matching.query_to_tag_matching_report,
        "main",
        lambda argv: calls.append(("report", argv)),
    )
    monkeypatch.setattr(
        query_to_tag_matching,
        "_validate_all_matching_not_truncated",
        lambda directory: calls.append(("validate", [str(directory)])),
    )

    query_to_tag_matching.main(
        ["--benchmark", "atant", "--output-dir", str(tmp_path)]
    )

    assert [name for name, _ in calls] == [
        "normalization", "tag_matching", "tag_matching", "validate", "embedding", "report"
    ]
    all_matching = calls[2][1]
    assert "--tag-budget" in all_matching
    assert str(query_to_tag_matching.ALL_MATCHING_LIMIT) in all_matching
    assert all_matching.count("--strategy") == 3
    assert "--embedding-dir" in calls[-1][1]
    assert calls[-1][1][-1] == str(tmp_path)


def test_all_matching_validation_rejects_a_binding_safety_limit(tmp_path: Path) -> None:
    path = tmp_path / "per_query.csv"
    path.write_text(
        "ranked_tag_nodes_within_max_budget\n"
        f"{query_to_tag_matching.ALL_MATCHING_LIMIT}\n",
        encoding="utf-8",
    )

    try:
        query_to_tag_matching._validate_all_matching_not_truncated(tmp_path)
    except SystemExit as exc:
        assert "safety limit was reached" in str(exc)
    else:
        raise AssertionError("expected a binding all-matching limit to fail")


def test_public_experiment_runners_have_same_name_reports() -> None:
    for module in (source_coverage, query_to_tag_matching):
        report = Path(module.__file__).with_suffix(".md")
        text = report.read_text(encoding="utf-8")
        assert report.is_file()
        assert "## What this experiment tests" in text
        assert "## How to run it" in text
