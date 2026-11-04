from __future__ import annotations

import hashlib
import struct
from pathlib import Path

import pytest

from tools.prepare_retrieval_paper_data import corpus_content_digest
from tools.run_retrieval_paper_experiments import build_command
from src.evaluations.tag_graph.retrieval.experiments.baselines import _catalog


REPOSITORY_ROOT = Path(__file__).resolve().parents[2]


def test_generated_evaluation_results_are_ignored_by_default() -> None:
    ignore = (REPOSITORY_ROOT / ".gitignore").read_text(encoding="utf-8")

    assert "/artifacts/evaluation_results/" in ignore.splitlines()


def test_corpus_content_digest_uses_sorted_relative_paths_and_content(
    tmp_path: Path,
) -> None:
    (tmp_path / "nested").mkdir()
    (tmp_path / "nested/note.md").write_bytes(b"note")
    (tmp_path / "ingestion_manifest.json").write_bytes(b"manifest")
    (tmp_path / "ignored.csv").write_bytes(b"ignored")

    expected = hashlib.sha256()
    for relative, data in (
        ("ingestion_manifest.json", b"manifest"),
        ("nested/note.md", b"note"),
    ):
        encoded = relative.encode()
        expected.update(struct.pack(">I", len(encoded)))
        expected.update(encoded)
        expected.update(struct.pack(">Q", len(data)))
        expected.update(data)

    digest, count, size = corpus_content_digest(tmp_path)
    assert digest == expected.hexdigest()
    assert count == 2
    assert size == 12


def test_catalog_selects_the_requested_ingestion_model(tmp_path: Path) -> None:
    qwen = _catalog("main", tmp_path, "qwen3-small")
    gemma = _catalog("main", tmp_path, "gemma")

    assert qwen["locomo"].corpus.as_posix().endswith("openai/qwen3-small")
    assert gemma["locomo"].corpus.as_posix().endswith("openai/gemma")


def test_build_smoke_command_for_neural_experiment(tmp_path: Path) -> None:
    command = build_command(
        5,
        output_root=tmp_path,
        python="python",
        smoke=True,
        benchmarks=("locomo",),
        allow_download=True,
        ingestion_model="gemma",
    )

    assert command[:3] == [
        "python",
        "-m",
        "src.evaluations.tag_graph.retrieval.experiments.ranking",
    ]
    assert command[-4:] == [
        "--benchmark",
        "locomo",
        "--smoke",
        "--allow-download",
    ]
    assert str(tmp_path / "gemma/ranking") in command
    assert command[command.index("--ingestion-model") + 1] == "gemma"
    assert command[command.index("--candidate-results") + 1] == str(
        tmp_path / "gemma/tag_text_fusion/every/channel_candidates.csv"
    )
    assert command[command.index("--candidate-condition") + 1] == "tags_gated_facet"


def test_graph_ranking_uses_same_model_experiment5_selection(tmp_path: Path) -> None:
    command = build_command(
        6,
        output_root=tmp_path,
        python="python",
        smoke=False,
        benchmarks=(),
        allow_download=False,
        ingestion_model="gemma",
    )

    assert command[command.index("--experiment5-selection") + 1] == str(
        tmp_path / "gemma/ranking/selected.json"
    )
    assert command[command.index("--candidate-results") + 1] == str(
        tmp_path / "gemma/tag_text_fusion/every/channel_candidates.csv"
    )
    assert command[command.index("--candidate-condition") + 1] == "tags_gated_facet"


@pytest.mark.parametrize("experiment", (5, 6))
def test_ranking_experiments_add_existing_completed_case_candidate_supplement(
    tmp_path: Path,
    experiment: int,
) -> None:
    supplement = (
        tmp_path
        / "qwen3-small/tag_text_fusion_current/every/"
        "newly_completed_s_cleaned_cases/channel_candidates.csv"
    )
    supplement.parent.mkdir(parents=True)
    supplement.write_text("candidate shard", encoding="utf-8")

    command = build_command(
        experiment,
        output_root=tmp_path,
        python="python",
        smoke=False,
        benchmarks=(),
        allow_download=False,
        ingestion_model="qwen3-small",
    )

    candidate_inputs = [
        command[index + 1]
        for index, value in enumerate(command)
        if value == "--candidate-results"
    ]
    assert candidate_inputs == [
        str(tmp_path / "qwen3-small/tag_text_fusion/every/channel_candidates.csv"),
        str(supplement),
    ]


def test_tag_text_fusion_uses_same_model_experiment2_selection(
    tmp_path: Path,
) -> None:
    command = build_command(
        3,
        output_root=tmp_path,
        python="python",
        smoke=False,
        benchmarks=(),
        allow_download=True,
        ingestion_model="gemma",
        filter_track="any",
    )

    assert command[command.index("--experiment2-selection") + 1] == str(
        tmp_path
        / "gemma/query_to_tag_matching/note_filtering/dense/selected_any.json"
    )
    assert command[command.index("--selection-objective") + 1] == "any"
    assert str(tmp_path / "gemma/tag_text_fusion/any") in command
    assert "--allow-model-download" in command
