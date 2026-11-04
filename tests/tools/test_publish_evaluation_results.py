import json
from pathlib import Path
import subprocess

import pytest

from tools.publish_evaluation_results import (
    bundle_inventory,
    collect_bundle_files,
    initialize_branch,
    publish_run,
    safe_destination,
    validate_branch,
)


def test_safe_destination_rejects_git_and_parent_paths():
    assert safe_destination("relation_hierarchy_v1/experiments/05_ranking/run") == (
        "relation_hierarchy_v1/experiments/05_ranking/run"
    )
    for value in ("../run", "/absolute/run", ".git/config", "a/../../b"):
        with pytest.raises(ValueError):
            safe_destination(value)


def test_validate_branch():
    assert validate_branch("evaluation-results") == "evaluation-results"
    for value in ("../results", "results/", "-results", "results//x"):
        with pytest.raises(ValueError):
            validate_branch(value)


def test_collect_bundle_requires_run_manifest(tmp_path: Path):
    with pytest.raises(ValueError, match="run.json"):
        collect_bundle_files(tmp_path)

    (tmp_path / "run.json").write_text(json.dumps({"status": "complete"}))
    (tmp_path / "summary.csv").write_text("metric,value\nhit,1\n")
    files = collect_bundle_files(tmp_path)
    assert [path.name for path in files] == ["run.json", "summary.csv"]


def test_collect_bundle_rejects_plaintext_credentials(tmp_path: Path):
    (tmp_path / "run.json").write_text("{}")
    (tmp_path / "responses.jsonl").write_text(
        '{"OPENAI_API_KEY":"sk-proj-abcdefghijklmnopqrstuvwxyz012345"}\n'
    )
    with pytest.raises(ValueError, match="credential"):
        collect_bundle_files(tmp_path)


def test_collect_bundle_allows_benchmark_slugs_containing_sk(tmp_path: Path):
    (tmp_path / "run.json").write_text("{}")
    (tmp_path / "per_query.csv").write_text(
        "note_id\n"
        "desk-accessories-and-task-management-with-a-long-readable-slug\n"
    )

    assert {path.name for path in collect_bundle_files(tmp_path)} == {
        "run.json",
        "per_query.csv",
    }


def test_bundle_inventory_is_stable(tmp_path: Path):
    (tmp_path / "run.json").write_text("{}\n")
    (tmp_path / "summary.csv").write_text("metric,value\nhit,1\n")
    files = collect_bundle_files(tmp_path)
    first = bundle_inventory(tmp_path, files)
    second = bundle_inventory(tmp_path, reversed(files))
    assert first != second

    # The publisher passes sorted files, yielding a stable digest across reads.
    again = bundle_inventory(tmp_path, collect_bundle_files(tmp_path))
    assert first == again


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(repo), *args],
        check=True,
        stdout=subprocess.PIPE,
        text=True,
    ).stdout.strip()


def _make_repository(path: Path) -> None:
    subprocess.run(["git", "init", "-q", str(path)], check=True)
    _git(path, "config", "user.name", "Test Publisher")
    _git(path, "config", "user.email", "publisher@example.test")


def test_initialize_and_publish_to_independent_branch(tmp_path: Path):
    remote = tmp_path / "remote.git"
    subprocess.run(["git", "init", "-q", "--bare", str(remote)], check=True)

    dataset = tmp_path / "dataset"
    _make_repository(dataset)
    (dataset / "corpus.txt").write_text("published corpus\n")
    _git(dataset, "add", "corpus.txt")
    _git(dataset, "commit", "-qm", "corpus")
    _git(dataset, "branch", "-M", "main")
    _git(dataset, "remote", "add", "origin", str(remote))
    _git(dataset, "push", "-q", "-u", "origin", "main")

    code = tmp_path / "code"
    _make_repository(code)
    (code / "code.py").write_text("print('ok')\n")
    _git(code, "add", "code.py")
    _git(code, "commit", "-qm", "code")

    branch_commit = initialize_branch(dataset, "evaluation-results")
    initial_paths = _git(
        remote,
        "ls-tree",
        "-r",
        "--name-only",
        branch_commit,
    ).splitlines()
    assert initial_paths == ["README.md", "evaluation-index.json"]
    assert "corpus.txt" not in initial_paths

    source = tmp_path / "results"
    source.mkdir()
    (source / "run.json").write_text('{"status":"complete"}\n')
    (source / "summary.csv").write_text("metric,value\nhit,1\n")
    destination = "relation_hierarchy_v1/experiments/05_ranking/qwen/all/run-1"
    commit, manifest = publish_run(
        repo=dataset,
        branch="evaluation-results",
        source=source,
        destination=destination,
        code_repo=code,
    )

    paths = _git(remote, "ls-tree", "-r", "--name-only", commit).splitlines()
    assert f"{destination}/run.json" in paths
    assert f"{destination}/summary.csv" in paths
    assert f"{destination}/publication.json" in paths
    assert "corpus.txt" not in paths
    assert manifest["corpus"]["branch"] == "main"
    assert manifest["corpus"]["revision"] == _git(dataset, "rev-parse", "HEAD")
    assert manifest["corpus"]["branch_tip_at_publication"] == _git(
        dataset, "rev-parse", "origin/main"
    )
    assert manifest["code"]["dirty"] is False
