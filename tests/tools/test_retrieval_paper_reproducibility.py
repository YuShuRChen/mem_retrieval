from __future__ import annotations

import hashlib
import struct
from pathlib import Path

from tools.prepare_retrieval_paper_data import corpus_content_digest
from tools.run_retrieval_paper_experiments import build_command
from src.evaluations.tag_graph.retrieval.experiments.baselines import _catalog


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
