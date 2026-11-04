from __future__ import annotations

import os
import subprocess
from pathlib import Path

from deploy.ingestion.dirty_paths import DirtyPathJournal


REPOSITORY_SYNC = (
    Path(__file__).resolve().parents[2]
    / "deploy"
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
    environment.update(
        {
            "DATA_REPO_ROOT": str(checkout),
            "DATA_REPO_URL": str(remote),
            "DATA_REPO_BRANCH": "main",
            "DATA_REPO_LOCK_FILE": str(state / ".git.lock"),
            "DATA_REPO_MIGRATION_MARKER": str(state / ".migrated"),
            "LEGACY_UPLOAD_ROOTS": f"{legacy_gemma} {legacy_qwen}",
            "MIGRATE_LEGACY_UPLOAD_ROOTS": "true",
            "REPOSITORY_LOCK_FORCE_PYTHON": "true",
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
        cwd=REPOSITORY_SYNC.parents[2],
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
        cwd=REPOSITORY_SYNC.parents[2],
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


def test_prepare_allows_fresh_empty_split_publication_branch(tmp_path: Path) -> None:
    remote = initialize_remote(tmp_path)
    environment, checkout = repository_environment(tmp_path, remote)
    environment.update(
        {
            "DATA_REPO_PUBLICATION_LAYOUT": "split_archives_v1",
            "DATA_REPO_ARTIFACTS_BRANCH": "artifacts",
            "MIGRATE_LEGACY_UPLOAD_ROOTS": "false",
        }
    )

    result = run_helper(environment, "prepare_data_repository")

    assert result.returncode == 0
    assert "skipping empty publication" in result.stdout
    assert (checkout / ".git").is_dir()


def test_validate_skips_reinstall_when_lfs_is_already_configured(tmp_path: Path) -> None:
    remote = initialize_remote(tmp_path)
    environment, checkout = repository_environment(tmp_path, remote)
    run_helper(environment, "prepare_data_repository")

    run(["git", "config", "--local", "filter.lfs.clean", "git-lfs clean -- %f"], cwd=checkout)
    run(["git", "config", "--local", "filter.lfs.smudge", "git-lfs smudge -- %f"], cwd=checkout)
    run(["git", "config", "--local", "filter.lfs.process", "git-lfs filter-process"], cwd=checkout)
    run(["git", "config", "--local", "filter.lfs.required", "true"], cwd=checkout)
    hook = checkout / ".git" / "hooks" / "pre-push"
    hook.write_text("#!/bin/sh\ngit lfs pre-push \"$@\"\n")
    hook.chmod(0o755)

    fake_bin = tmp_path / "fake-bin"
    fake_bin.mkdir()
    marker = tmp_path / "unexpected-lfs-install"
    fake_lfs = fake_bin / "git-lfs"
    fake_lfs.write_text(f"#!/bin/sh\ntouch '{marker}'\nexit 99\n")
    fake_lfs.chmod(0o755)
    environment["PATH"] = f"{fake_bin}:{environment['PATH']}"
    environment["DATA_REPO_INSTALL_LFS"] = "true"

    result = run_helper(environment, "validate_repository_checkout")

    assert "Git LFS is already configured" in result.stdout
    assert not marker.exists()


def test_fetch_tracks_new_branch_with_blob_filter_and_retries(tmp_path: Path) -> None:
    remote = initialize_remote(tmp_path)
    environment, checkout = repository_environment(tmp_path, remote)
    run(["git", "clone", "--branch", "main", str(remote), str(checkout)])
    environment["DATA_REPO_BRANCH"] = "replacement"
    run(["git", "branch", "replacement"], cwd=checkout)
    run(["git", "push", "origin", "replacement"], cwd=checkout)
    run(["git", "update-ref", "-d", "refs/remotes/origin/replacement"], cwd=checkout)

    result = run_helper(environment, """
fetch_calls=0
git_with_hf_auth() {
  fetch_calls=$((fetch_calls + 1))
  if [ "$fetch_calls" -eq 1 ]; then return 128; fi
  echo "fetch_arguments=$*"
  command git "$@"
}
sleep() { :; }
fetch_repository_branch
echo "fetch_calls=$fetch_calls"
""")

    assert "fetch_calls=2" in result.stdout
    assert "Branch fetch failed (1/3)" in result.stdout
    assert "fetch_arguments=-c protocol.version=1" in result.stdout
    assert "--filter=blob:none origin +refs/heads/replacement:" in result.stdout
    assert run(
        ["git", "rev-parse", "refs/remotes/origin/replacement"], cwd=checkout
    ).stdout == run(["git", "rev-parse", "replacement"], cwd=checkout).stdout


def test_split_publication_can_be_deferred_at_startup_only(tmp_path: Path) -> None:
    remote = initialize_remote(tmp_path)
    environment, _checkout = repository_environment(tmp_path, remote)
    run_helper(environment, "prepare_data_repository")
    environment.update(
        {
            "DATA_REPO_PUBLICATION_LAYOUT": "split_archives_v1",
            "DATA_REPO_PUBLISH_ON_STARTUP": "false",
        }
    )

    result = run_helper(environment, """
split_calls=0
stage_calls=0
split_publication() {
  split_calls=$((split_calls + 1))
}
git() {
  case " $* " in
    *" add -A "*) stage_calls=$((stage_calls + 1)) ;;
  esac
  command git "$@"
}
commit_and_push_locked startup test
echo "startup_stage_calls=$stage_calls"
commit_and_push_locked periodic test
commit_and_push_locked periodic test
echo "split_calls=$split_calls"
echo "total_stage_calls=$stage_calls"
""")

    assert "Startup checkpoint deferred" in result.stdout
    assert "startup_stage_calls=0" in result.stdout
    assert "split_calls=2" in result.stdout
    assert "Running one full checkpoint" in result.stdout
    assert "total_stage_calls=1" in result.stdout


def test_split_publication_can_defer_auxiliary_archives(tmp_path: Path) -> None:
    remote = initialize_remote(tmp_path)
    environment, _checkout = repository_environment(tmp_path, remote)
    environment.update(
        {
            "DATA_REPO_PUBLICATION_LAYOUT": "split_archives_v1",
            "DATA_REPO_ARTIFACTS_BRANCH": "artifacts",
            "DATA_REPO_PUBLISH_ARTIFACTS": "false",
        }
    )

    result = run_helper(
        environment,
        """
python3() { printf '%s\n' "$*"; }
split_publication --changed-paths-file dirty.json
""",
    )

    assert "--defer-artifacts" in result.stdout
    assert "--changed-paths-file dirty.json" in result.stdout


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


def test_split_checkpoint_stages_only_journaled_case_paths(tmp_path: Path) -> None:
    remote = initialize_remote(tmp_path)
    environment, checkout = repository_environment(tmp_path, remote)
    run_helper(environment, "prepare_data_repository")
    dirty_root = tmp_path / "dirty"
    environment.update(
        {
            "DATA_REPO_PUBLICATION_LAYOUT": "split_archives_v1",
            "DATA_REPO_ARTIFACTS_BRANCH": "artifacts",
            "DATA_REPO_DIRTY_ROOT": str(dirty_root),
        }
    )
    relative_case = "run/benchmark/tag_graph/openai/model/case-1"
    case_file = checkout / relative_case / "note.md"
    case_file.parent.mkdir(parents=True)
    case_file.write_text("case update\n")
    unrelated = checkout / "unrelated.tmp"
    unrelated.write_text("must remain untracked\n")
    DirtyPathJournal(dirty_root).mark(relative_case, active=False)
    DirtyPathJournal(dirty_root).initialize()

    result = run_helper(
        environment,
        """
split_publication() { echo "split_args=$*"; }
repository_checkpoint periodic test
""",
    )

    assert "--changed-paths-file" in result.stdout
    assert run(["git", "show", f"HEAD:{relative_case}/note.md"], cwd=checkout).stdout == "case update\n"
    assert "?? unrelated.tmp" in run(["git", "status", "--porcelain"], cwd=checkout).stdout
    assert DirtyPathJournal(dirty_root).snapshot() == []


def test_compaction_rebuilds_index_without_raw_ingestion_artifacts(
    tmp_path: Path,
) -> None:
    remote = initialize_remote(tmp_path)
    environment, checkout = repository_environment(tmp_path, remote)
    run_helper(environment, "prepare_data_repository")
    environment.update(
        {
            "DATA_REPO_PUBLICATION_LAYOUT": "split_archives_v1",
            "DATA_REPO_ARTIFACTS_BRANCH": "artifacts",
            "DATA_REPO_DIRTY_ROOT": str(tmp_path / "dirty"),
        }
    )
    case = checkout / "run/benchmark/tag_graph/openai/model/case-1"
    (case / ".ingestion_audit").mkdir(parents=True)
    (case / "ingestion_manifest.json").write_text('{"pipeline_version":"v6"}\n')
    (case / "note.md").write_text("note\n")
    (case / ("a" * 40 + ".json")).write_text('{"text":"cached"}\n')
    (case / ".ingestion_audit/turn.json").write_text('{"audit":true}\n')
    (case / "_diagnostics").mkdir()
    (case / "_diagnostics/retry.json").write_text('{"retry":true}\n')
    run(["git", "add", "-A"], cwd=checkout)
    run(["git", "commit", "-m", "raw artifacts"], cwd=checkout)

    result = run_helper(
        environment,
        """
split_publication() { echo compact-published; }
compact_repository_artifacts
""",
    )

    tracked = set(run(["git", "ls-files"], cwd=checkout).stdout.splitlines())
    prefix = "run/benchmark/tag_graph/openai/model/case-1/"
    assert prefix + "note.md" in tracked
    assert prefix + ".resume/state.tar.gz" in tracked
    assert prefix + ("a" * 40 + ".json") not in tracked
    assert prefix + ".ingestion_audit/turn.json" not in tracked
    assert prefix + "_diagnostics/retry.json" not in tracked
    assert "compact-published" in result.stdout
    assert DirtyPathJournal(Path(environment["DATA_REPO_DIRTY_ROOT"])).is_initialized()


def test_compaction_can_replace_obsolete_git_history_with_single_snapshot(
    tmp_path: Path,
) -> None:
    remote = initialize_remote(tmp_path)
    environment, checkout = repository_environment(tmp_path, remote)
    run_helper(environment, "prepare_data_repository")
    environment.update(
        {
            "DATA_REPO_PUBLICATION_LAYOUT": "split_archives_v1",
            "DATA_REPO_ARTIFACTS_BRANCH": "artifacts",
            "DATA_REPO_DIRTY_ROOT": str(tmp_path / "dirty"),
            "DATA_REPO_REINITIALIZE_AFTER_COMPACTION": "true",
        }
    )
    case = checkout / "run/benchmark/tag_graph/openai/model/case-1"
    (case / ".ingestion_audit").mkdir(parents=True)
    (case / "ingestion_manifest.json").write_text('{"pipeline_version":"v6"}\n')
    (case / "note.md").write_text("note\n")
    (case / ("b" * 40 + ".json")).write_text('{"text":"cached"}\n')
    (case / ".ingestion_audit/turn.json").write_text('{"audit":true}\n')
    run(["git", "add", "-A"], cwd=checkout)
    run(["git", "commit", "-m", "obsolete history"], cwd=checkout)

    result = run_helper(
        environment,
        """
split_publication() { echo compact-published; }
compact_repository_artifacts
""",
    )

    assert run(["git", "rev-list", "--count", "HEAD"], cwd=checkout).stdout == "1\n"
    assert run(["git", "remote", "get-url", "origin"], cwd=checkout).stdout == (
        str(remote) + "\n"
    )
    assert not Path(str(checkout) + ".git-backup-retention-v1").exists()
    assert "Discarded superseded local Git history" in result.stdout


def test_compaction_can_defer_legacy_bundling_while_preserving_raw_state(
    tmp_path: Path,
) -> None:
    remote = initialize_remote(tmp_path)
    environment, checkout = repository_environment(tmp_path, remote)
    run_helper(environment, "prepare_data_repository")
    environment.update(
        {
            "DATA_REPO_PUBLICATION_LAYOUT": "split_archives_v1",
            "DATA_REPO_ARTIFACTS_BRANCH": "artifacts",
            "DATA_REPO_DIRTY_ROOT": str(tmp_path / "dirty"),
            "DATA_REPO_REINITIALIZE_AFTER_COMPACTION": "true",
            "DATA_REPO_BUNDLE_EXISTING_STATE_ON_COMPACT": "false",
            "DATA_REPO_PUBLISH_ARTIFACTS": "false",
        }
    )
    case = checkout / "run/benchmark/tag_graph/openai/model/case-1"
    (case / ".ingestion_audit").mkdir(parents=True)
    (case / "ingestion_manifest.json").write_text('{"pipeline_version":"v6"}\n')
    (case / "note.md").write_text("note\n")
    cache = case / ("c" * 40 + ".json")
    cache.write_text('{"text":"cached"}\n')
    audit = case / ".ingestion_audit/turn.json"
    audit.write_text('{"audit":true}\n')

    result = run_helper(
        environment,
        r"""
rebuild_primary_source_snapshot() {
  git -C "$DATA_REPO_ROOT" add -f .gitignore \
    run/benchmark/tag_graph/openai/model/case-1/note.md \
    run/benchmark/tag_graph/openai/model/case-1/ingestion_manifest.json
  git -C "$DATA_REPO_ROOT" commit -m rebuilt-source
  echo source-rebuilt
}
split_publication() { echo compact-published; }
compact_repository_artifacts
""",
    )

    tracked = set(run(["git", "ls-files"], cwd=checkout).stdout.splitlines())
    prefix = "run/benchmark/tag_graph/openai/model/case-1/"
    assert prefix + "note.md" in tracked
    assert prefix + ("c" * 40 + ".json") not in tracked
    assert prefix + ".ingestion_audit/turn.json" not in tracked
    assert not (case / ".resume/state.tar.gz").exists()
    assert cache.is_file()
    assert audit.is_file()
    assert "Deferring historical bundles" in result.stdout
    assert "source-rebuilt" in result.stdout
    assert "compact-published" in result.stdout


def test_compaction_resumes_after_interrupted_source_reinitialization(
    tmp_path: Path,
) -> None:
    remote = initialize_remote(tmp_path)
    environment, checkout = repository_environment(tmp_path, remote)
    run_helper(environment, "prepare_data_repository")
    environment.update(
        {
            "DATA_REPO_PUBLICATION_LAYOUT": "split_archives_v1",
            "DATA_REPO_ARTIFACTS_BRANCH": "artifacts",
            "DATA_REPO_DIRTY_ROOT": str(tmp_path / "dirty"),
            "DATA_REPO_REINITIALIZE_AFTER_COMPACTION": "true",
            "DATA_REPO_BUNDLE_EXISTING_STATE_ON_COMPACT": "false",
            "DATA_REPO_PUBLISH_ARTIFACTS": "false",
            "DATA_REPO_DELETE_BACKUP_AFTER_COMPACTION": "false",
        }
    )
    case = checkout / "run/benchmark/tag_graph/openai/model/case-1"
    case.mkdir(parents=True)
    (case / "ingestion_manifest.json").write_text('{"pipeline_version":"v6"}\n')
    (case / "note.md").write_text("note\n")
    cache = case / ("d" * 40 + ".json")
    cache.write_text('{"text":"cached"}\n')

    backup = Path(str(checkout) + ".git-backup-retention-v1")
    (checkout / ".git").rename(backup)
    run(["git", "init", "--initial-branch=main"], cwd=checkout)
    run(["git", "config", "user.name", "interrupted"], cwd=checkout)
    run(["git", "config", "user.email", "interrupted@example.com"], cwd=checkout)
    (checkout / "partial.txt").write_text("incomplete replacement\n")
    run(["git", "add", "partial.txt"], cwd=checkout)
    run(["git", "commit", "-m", "partial replacement"], cwd=checkout)

    prepare_result = run_helper(environment, "refresh_repository_checkout")
    assert "deferring continuation validation" in prepare_result.stdout

    result = run_helper(
        environment,
        r"""
rebuild_primary_source_snapshot() {
  git -C "$DATA_REPO_ROOT" add -f .gitignore \
    run/benchmark/tag_graph/openai/model/case-1/note.md \
    run/benchmark/tag_graph/openai/model/case-1/ingestion_manifest.json
  git -C "$DATA_REPO_ROOT" commit -m rebuilt-source
}
split_publication() { echo compact-published; }
compact_repository_artifacts
""",
    )

    assert "Resuming interrupted source reinitialization" in result.stdout
    assert run(["git", "rev-list", "--count", "HEAD"], cwd=checkout).stdout == "1\n"
    assert cache.is_file()
    assert backup.exists()
    assert "Deferred deletion of superseded Git history" in result.stdout


def test_failed_incremental_stage_keeps_dirty_marker(tmp_path: Path) -> None:
    remote = initialize_remote(tmp_path)
    environment, checkout = repository_environment(tmp_path, remote)
    run_helper(environment, "prepare_data_repository")
    dirty_root = tmp_path / "dirty"
    relative_case = "run/benchmark/tag_graph/openai/model/case-1"
    case_file = checkout / relative_case / "note.md"
    case_file.parent.mkdir(parents=True)
    case_file.write_text("case update\n")
    DirtyPathJournal(dirty_root).mark(relative_case, active=False)
    DirtyPathJournal(dirty_root).initialize()
    environment.update(
        {
            "DATA_REPO_PUBLICATION_LAYOUT": "split_archives_v1",
            "DATA_REPO_ARTIFACTS_BRANCH": "artifacts",
            "DATA_REPO_DIRTY_ROOT": str(dirty_root),
        }
    )

    result = run_helper(
        environment,
        """
split_publication() { return 0; }
git() {
  case " $* " in
    *" add -A "*) return 128 ;;
  esac
  command git "$@"
}
repository_checkpoint periodic test
""",
        check=False,
    )

    assert result.returncode != 0
    assert len(DirtyPathJournal(dirty_root).snapshot()) == 1


def test_primary_only_checkpoint_skips_resume_bundle_repacking(
    tmp_path: Path,
) -> None:
    remote = initialize_remote(tmp_path)
    environment, checkout = repository_environment(tmp_path, remote)
    run_helper(environment, "prepare_data_repository")
    dirty_root = tmp_path / "dirty"
    relative_case = "run/benchmark/tag_graph/openai/model/case-1"
    case_file = checkout / relative_case / "note.md"
    case_file.parent.mkdir(parents=True)
    case_file.write_text("case update\n")
    DirtyPathJournal(dirty_root).mark(relative_case, active=False)
    DirtyPathJournal(dirty_root).initialize()
    bundler_marker = tmp_path / "unexpected-bundler"
    environment.update(
        {
            "DATA_REPO_PUBLICATION_LAYOUT": "split_archives_v1",
            "DATA_REPO_ARTIFACTS_BRANCH": "artifacts",
            "DATA_REPO_DIRTY_ROOT": str(dirty_root),
            "DATA_REPO_PUBLISH_ARTIFACTS": "false",
            "BUNDLER_MARKER": str(bundler_marker),
        }
    )

    result = run_helper(
        environment,
        r"""
python3() {
  case " $* " in
    *" artifact_retention.py "*) touch "$BUNDLER_MARKER"; return 99 ;;
  esac
  command python3 "$@"
}
split_publication() { return 0; }
repository_checkpoint periodic test
""",
    )

    assert "skipping checkpoint-time resume bundling" in result.stdout
    assert not bundler_marker.exists()


def test_final_split_checkpoint_reconciles_unjournaled_files(tmp_path: Path) -> None:
    remote = initialize_remote(tmp_path)
    environment, checkout = repository_environment(tmp_path, remote)
    run_helper(environment, "prepare_data_repository")
    dirty_root = tmp_path / "dirty"
    DirtyPathJournal(dirty_root).initialize()
    environment.update(
        {
            "DATA_REPO_PUBLICATION_LAYOUT": "split_archives_v1",
            "DATA_REPO_ARTIFACTS_BRANCH": "artifacts",
            "DATA_REPO_DIRTY_ROOT": str(dirty_root),
        }
    )
    unjournaled = checkout / "run-state.json"
    unjournaled.write_text('{"complete":true}\n')

    result = run_helper(
        environment,
        """
split_publication() { echo "split_args=$*"; }
repository_checkpoint final matrix
""",
    )

    assert "--changed-paths-file" not in result.stdout
    assert run(["git", "show", "HEAD:run-state.json"], cwd=checkout).stdout == (
        '{"complete":true}\n'
    )


def test_prepare_clears_stale_git_locks_from_terminated_process(
    tmp_path: Path,
) -> None:
    remote = initialize_remote(tmp_path)
    environment, checkout = repository_environment(tmp_path, remote)
    run_helper(environment, "prepare_data_repository")
    index_lock = checkout / ".git" / "index.lock"
    head_lock = checkout / ".git" / "HEAD.lock"
    branch_lock = checkout / ".git" / "refs" / "heads" / "main.lock"
    index_lock.write_text("stale\n")
    head_lock.write_text("stale\n")
    branch_lock.write_text("stale\n")

    result = run_helper(environment, "prepare_data_repository")

    assert "Removing 3 stale Git lock file(s)" in result.stdout
    assert not index_lock.exists()
    assert not head_lock.exists()
    assert not branch_lock.exists()
    assert run(["git", "config", "--get", "gc.auto"], cwd=checkout).stdout == "0\n"
    assert (
        run(["git", "config", "--get", "maintenance.auto"], cwd=checkout).stdout
        == "false\n"
    )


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


def test_checkpoint_retries_disappearing_file_race(tmp_path: Path) -> None:
    remote = initialize_remote(tmp_path)
    environment, checkout = repository_environment(tmp_path, remote)
    run_helper(environment, "prepare_data_repository")
    (checkout / "new.txt").write_text("new\n")
    result = run_helper(environment, """
stage_calls=0
git() {
  case " $* " in
    *" add -A "*)
      stage_calls=$((stage_calls + 1))
      if [ "$stage_calls" -eq 1 ]; then
        echo "fatal: unable to stat 'cache.json': No such file or directory" >&2
        return 128
      fi
      ;;
  esac
  command git "$@"
}
repository_checkpoint periodic test
echo "stage_attempts=$stage_calls"
""")
    assert "stage_attempts=2" in result.stdout
    assert run(["git", "show", "main:new.txt"], cwd=remote).stdout == "new\n"


def test_checkpoint_uses_index_only_commit_plumbing(tmp_path: Path) -> None:
    remote = initialize_remote(tmp_path)
    environment, checkout = repository_environment(tmp_path, remote)
    run_helper(environment, "prepare_data_repository")
    (checkout / "new.txt").write_text("new\n")

    result = run_helper(environment, """
git() {
  local argument
  for argument in "$@"; do
    if [ "$argument" = commit ]; then
      echo "porcelain commit must not run" >&2
      return 99
    fi
  done
  command git "$@"
}
repository_checkpoint periodic test
""")

    assert "Created checkpoint commit" in result.stdout
    assert run(["git", "show", "main:new.txt"], cwd=remote).stdout == "new\n"


def test_checkpoint_uploads_prior_commits_when_staging_fails(tmp_path: Path) -> None:
    remote = initialize_remote(tmp_path)
    environment, checkout = repository_environment(tmp_path, remote)
    run_helper(environment, "prepare_data_repository")
    (checkout / "committed.txt").write_text("durable\n")
    run(["git", "add", "."], cwd=checkout)
    run(["git", "commit", "-m", "unuploaded result"], cwd=checkout)
    (checkout / "pending.txt").write_text("pending\n")
    result = run_helper(environment, """
stage_calls=0
git() {
  case " $* " in
    *" add -A "*)
      stage_calls=$((stage_calls + 1))
      echo "fatal: permission denied" >&2
      return 128
      ;;
  esac
  command git "$@"
}
repository_checkpoint periodic test
result=$?
echo "stage_attempts=$stage_calls"
exit "$result"
""", check=False)
    assert result.returncode != 0
    assert "stage_attempts=1" in result.stdout
    assert "still uploading previously committed data" in result.stdout
    assert run(["git", "rev-parse", "main"], cwd=remote).stdout == run(
        ["git", "rev-parse", "HEAD"], cwd=checkout
    ).stdout
    assert "pending.txt" in run(["git", "status", "--porcelain"], cwd=checkout).stdout


def test_push_batches_backlog_and_shrinks_failed_batches(tmp_path: Path) -> None:
    remote = initialize_remote(tmp_path)
    environment, checkout = repository_environment(tmp_path, remote)
    run_helper(environment, "prepare_data_repository")
    for index in range(25):
        (checkout / "result.txt").write_text(f"{index}\n")
        run(["git", "add", "."], cwd=checkout)
        run(["git", "commit", "-m", f"result {index}"], cwd=checkout)
    result = run_helper(environment, """
push_calls=0
git() {
  case " $* " in
    *" push "*)
      push_calls=$((push_calls + 1))
      if [ "$push_calls" -eq 1 ]; then return 128; fi
      ;;
  esac
  command git "$@"
}
push_repository_commits
echo "push_calls=$push_calls"
""")
    assert "reducing to 5 commit(s)" in result.stdout
    assert "push_calls=6" in result.stdout
    assert run(["git", "rev-parse", "main"], cwd=remote).stdout == run(
        ["git", "rev-parse", "HEAD"], cwd=checkout
    ).stdout


def test_push_keeps_successful_batches_when_later_upload_fails(tmp_path: Path) -> None:
    remote = initialize_remote(tmp_path)
    environment, checkout = repository_environment(tmp_path, remote)
    run_helper(environment, "prepare_data_repository")
    commits = []
    for index in range(12):
        (checkout / "result.txt").write_text(f"{index}\n")
        run(["git", "add", "."], cwd=checkout)
        run(["git", "commit", "-m", f"result {index}"], cwd=checkout)
        commits.append(run(["git", "rev-parse", "HEAD"], cwd=checkout).stdout)
    result = run_helper(environment, """
push_calls=0
git() {
  case " $* " in
    *" push "*)
      push_calls=$((push_calls + 1))
      if [ "$push_calls" -gt 1 ]; then return 128; fi
      ;;
  esac
  command git "$@"
}
push_repository_commits
""", check=False)
    assert result.returncode != 0
    assert run(["git", "rev-parse", "main"], cwd=remote).stdout == commits[9]
    assert run(["git", "rev-parse", "HEAD"], cwd=checkout).stdout == commits[-1]


def test_hard_file_limit_does_not_trigger_smaller_batch_retries(tmp_path: Path) -> None:
    remote = initialize_remote(tmp_path)
    environment, checkout = repository_environment(tmp_path, remote)
    run_helper(environment, "prepare_data_repository")
    run(["git", "commit", "--allow-empty", "-m", "unuploaded"], cwd=checkout)
    result = run_helper(environment, """
push_calls=0
git() {
  case " $* " in
    *" push "*)
      push_calls=$((push_calls + 1))
      echo 'Your push was rejected because it contains too many files.' >&2
      return 128
      ;;
  esac
  command git "$@"
}
push_repository_commits
result=$?
echo "push_calls=$push_calls"
exit "$result"
""", check=False)
    assert result.returncode != 0
    assert "push_calls=1" in result.stdout
    assert "requires intervention" in result.stdout
