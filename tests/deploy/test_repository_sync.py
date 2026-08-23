from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path


REPOSITORY_SYNC = (
    Path(__file__).resolve().parents[2]
    / "deploy"
    / "nautilus"
    / "ingestion"
    / "repository-sync.sh"
)


def run(command: list[str], *, cwd: Path | None = None) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        command,
        cwd=cwd,
        check=True,
        text=True,
        capture_output=True,
    )


def initialize_remote(tmp_path: Path) -> Path:
    remote = tmp_path / "remote.git"
    seed = tmp_path / "seed"
    run(["git", "init", "--bare", "--initial-branch=main", str(remote)])
    run(["git", "init", "--initial-branch=main", str(seed)])
    run(["git", "config", "user.name", "test"], cwd=seed)
    run(["git", "config", "user.email", "test@example.com"], cwd=seed)
    (seed / ".gitattributes").write_text("*.bin filter=lfs diff=lfs merge=lfs -text\n")
    seed_file = seed / "locomo" / "seed.txt"
    seed_file.parent.mkdir(parents=True)
    seed_file.write_text("seed\n")
    run(["git", "add", "."], cwd=seed)
    run(["git", "commit", "-m", "seed"], cwd=seed)
    run(["git", "remote", "add", "origin", str(remote)], cwd=seed)
    run(["git", "push", "-u", "origin", "main"], cwd=seed)
    return remote


def repository_environment(tmp_path: Path, remote: Path) -> tuple[dict[str, str], Path]:
    state = tmp_path / "state"
    state.mkdir()
    legacy_gemma = state / "hf-upload"
    legacy_qwen = state / "hf-upload-qwen3-small"
    for root, model in ((legacy_gemma, "gemma"), (legacy_qwen, "qwen3-small")):
        note = root / "locomo" / "locomo10" / "tag_graph" / "openai" / model / "note.md"
        note.parent.mkdir(parents=True)
        note.write_text(f"{model}\n")

    checkout = state / "four_pass_ingestion"
    environment = os.environ.copy()
    if shutil.which("flock") is None:
        test_bin = tmp_path / "bin"
        test_bin.mkdir()
        flock = test_bin / "flock"
        flock.write_text("#!/bin/sh\nexit 0\n")
        flock.chmod(0o755)
        environment["PATH"] = f"{test_bin}:{environment['PATH']}"
    environment.update(
        {
            "DATA_REPO_ROOT": str(checkout),
            "DATA_REPO_URL": str(remote),
            "DATA_REPO_BRANCH": "main",
            "DATA_REPO_LOCK_FILE": str(state / ".git.lock"),
            "DATA_REPO_MIGRATION_MARKER": str(state / ".migrated"),
            "LEGACY_UPLOAD_ROOTS": f"{legacy_gemma} {legacy_qwen}",
            "DATA_REPO_INSTALL_LFS": "false",
            "HF_TOKEN": "test-token",
        }
    )
    return environment, checkout


def run_helper(
    environment: dict[str, str],
    command: str,
    *,
    check: bool = True,
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["bash", "-c", f'source "{REPOSITORY_SYNC}"; {command}'],
        cwd=REPOSITORY_SYNC.parents[3],
        env=environment,
        check=check,
        text=True,
        capture_output=True,
    )


def run_repository_command(
    environment: dict[str, str],
    *arguments: str,
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["bash", str(REPOSITORY_SYNC), *arguments],
        cwd=REPOSITORY_SYNC.parents[3],
        env=environment,
        check=True,
        text=True,
        capture_output=True,
    )


def test_prepare_migrates_into_git_checkout_and_pushes(tmp_path: Path) -> None:
    remote = initialize_remote(tmp_path)
    environment, checkout = repository_environment(tmp_path, remote)

    run_helper(environment, "prepare_data_repository")

    assert (checkout / ".git").is_dir()
    assert (checkout / "locomo/locomo10/tag_graph/openai/gemma/note.md").is_file()
    assert (checkout / "locomo/locomo10/tag_graph/openai/qwen3-small/note.md").is_file()
    assert Path(environment["DATA_REPO_MIGRATION_MARKER"]).is_file()

    verification = tmp_path / "verification"
    run(["git", "clone", str(remote), str(verification)])
    assert (verification / "locomo/locomo10/tag_graph/openai/gemma/note.md").is_file()
    assert (verification / "locomo/locomo10/tag_graph/openai/qwen3-small/note.md").is_file()


def test_checkpoint_pushes_new_files_and_restart_is_idempotent(tmp_path: Path) -> None:
    remote = initialize_remote(tmp_path)
    environment, checkout = repository_environment(tmp_path, remote)

    run_helper(environment, "prepare_data_repository")
    new_note = checkout / "locomo/locomo10/tag_graph/openai/gpt-oss/new.md"
    new_note.parent.mkdir(parents=True)
    new_note.write_text("new\n")
    run_repository_command(environment, "checkpoint", "periodic", "locomo/gpt-oss")
    run_helper(environment, "prepare_data_repository")

    verification = tmp_path / "verification"
    run(["git", "clone", str(remote), str(verification)])
    assert (verification / "locomo/locomo10/tag_graph/openai/gpt-oss/new.md").is_file()
    assert not run(["git", "status", "--porcelain"], cwd=checkout).stdout


def test_prepare_refuses_remote_advance_with_uncommitted_data(tmp_path: Path) -> None:
    remote = initialize_remote(tmp_path)
    environment, checkout = repository_environment(tmp_path, remote)
    run_helper(environment, "prepare_data_repository")

    external = tmp_path / "external"
    run(["git", "clone", str(remote), str(external)])
    run(["git", "config", "user.name", "external"], cwd=external)
    run(["git", "config", "user.email", "external@example.com"], cwd=external)
    (external / "remote-change.txt").write_text("remote\n")
    run(["git", "add", "."], cwd=external)
    run(["git", "commit", "-m", "remote change"], cwd=external)
    run(["git", "push", "origin", "main"], cwd=external)

    local_change = checkout / "local-change.txt"
    local_change.write_text("local\n")
    result = run_helper(environment, "prepare_data_repository", check=False)

    assert result.returncode != 0
    assert "Origin advanced" in result.stdout
    assert local_change.read_text() == "local\n"
