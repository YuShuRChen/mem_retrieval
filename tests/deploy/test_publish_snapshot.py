from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import pytest

from deploy.ingestion import publish_snapshot as publisher


def command(*args, cwd=None):
    return subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True).stdout.decode().strip()


@pytest.fixture
def snapshot(tmp_path):
    remote = tmp_path / "remote.git"
    repo = tmp_path / "source"
    command("init", "--bare", "--initial-branch=main", str(remote))
    command("init", "--initial-branch=main", str(repo))
    command("config", "user.name", "test", cwd=repo)
    command("config", "user.email", "test@example.com", cwd=repo)
    case = repo / "benchmark/data/tag_graph/provider/model/case1"
    case.mkdir(parents=True)
    files = {"note.md": "note body", "ontology.md": "ontology", "ingestion_manifest.json": '{"pipeline_version":"v6"}',
             "a" * 40 + ".json": '{"text":"cached"}', ".ingestion_audit/note.json": '{"audit":true}',
             "_diagnostics/failure.json": '{"error":"evidence"}', "bad.json.failed-1.txt": "raw failed output"}
    for name, body in files.items():
        target = case / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(body)
    (repo / "run-state.json").write_text('{"retry":1}')
    command("add", ".", cwd=repo)
    command("commit", "-m", "original", cwd=repo)
    command("remote", "add", "origin", str(remote), cwd=repo)
    command("push", "origin", "HEAD:main", "HEAD:four-pass-v6", cwd=repo)
    main = command("rev-parse", "HEAD", cwd=repo)
    (case / "note.md").write_text("latest note body")
    command("add", ".", cwd=repo)
    command("commit", "-m", "unuploaded latest notes", cwd=repo)
    return repo, remote, case, main


def publish(repo, **kwargs):
    return publisher.publish_snapshot(repo, "four-pass-v6", "four-pass-v6-artifacts", **kwargs)


def test_empty_publication_is_allowed_only_when_explicitly_requested(tmp_path):
    remote = tmp_path / "remote.git"
    repo = tmp_path / "source"
    command("init", "--bare", "--initial-branch=main", str(remote))
    command("init", "--initial-branch=main", str(repo))
    command("config", "user.name", "test", cwd=repo)
    command("config", "user.email", "test@example.com", cwd=repo)
    command("commit", "--allow-empty", "-m", "empty branch", cwd=repo)
    command("remote", "add", "origin", str(remote), cwd=repo)
    command("push", "origin", "HEAD:four-pass-v6", cwd=repo)

    with pytest.raises(ValueError, match="refusing empty publication"):
        publish(repo)

    result = publish(repo, allow_empty=True)
    assert result == {
        "empty": True,
        "source_snapshot": command("rev-parse", "HEAD", cwd=repo),
    }
    assert command("rev-parse", "four-pass-v6", cwd=remote) == command(
        "rev-parse", "HEAD", cwd=repo
    )


def test_split_preserves_source_and_main_and_restores_exact_artifacts(snapshot, tmp_path):
    repo, remote, case, main = snapshot
    source_head = command("rev-parse", "HEAD", cwd=repo)
    cache = case / ("a" * 40 + ".json")
    cache.write_text("live replacement not in snapshot")
    (case / "live.tmp").write_text("live file")
    source_status = command("status", "--porcelain", cwd=repo)
    metadata = publish(repo, chunk_bytes=100)
    assert command("rev-parse", "HEAD", cwd=repo) == source_head
    assert command("status", "--porcelain", cwd=repo) == source_status
    assert cache.read_text() == "live replacement not in snapshot"
    assert command("rev-parse", "main", cwd=remote) == main
    primary_names = command("ls-tree", "-r", "--name-only", "four-pass-v6", cwd=remote).splitlines()
    assert len(primary_names) == 4
    assert all(publisher.is_primary(name) or name == publisher.PRIMARY_INDEX for name in primary_names)
    assert command("show", "four-pass-v6:" + str((case / "note.md").relative_to(repo)), cwd=remote) == "latest note body"
    assert metadata["artifacts_complete"]
    index = publisher.Git(repo).load_json(metadata["artifacts_commit"], publisher.ARTIFACT_INDEX)
    assert index["complete"] and index["source_snapshot"] == source_head
    restored = tmp_path / "restored"
    publisher.restore_artifacts(repo, metadata["artifacts_commit"], restored)
    for name in command("ls-tree", "-r", "--name-only", source_head, cwd=repo).splitlines():
        if not publisher.is_primary(name):
            assert (restored / name).read_bytes() == publisher.Git(repo).run("show", f"{source_head}:{name}")
    assert not list(restored.rglob("note.md"))
    assert len(index["groups"][publisher.case_group(str(cache.relative_to(repo)))]["parts"]) == 4


def test_publication_is_idempotent_and_reuses_unchanged_case_archives(snapshot, monkeypatch):
    repo, remote, case, _ = snapshot
    first = publish(repo)
    first_tip = command("rev-parse", "four-pass-v6", cwd=remote)
    monkeypatch.setattr(publisher, "make_archives", lambda *a, **k: pytest.fail("must reuse unchanged artifacts"))
    assert publish(repo) == first
    assert command("rev-parse", "four-pass-v6", cwd=remote) == first_tip
    (case / "note.md").write_text("note changed without artifact change")
    command("add", ".", cwd=repo)
    command("commit", "-m", "note-only change", cwd=repo)
    second = publish(repo)
    assert second["artifacts_complete"]
    assert second["artifacts_commit"] != first["artifacts_commit"]  # New source identity, same archive blobs.


def test_incremental_publication_updates_only_dirty_case_group(snapshot, tmp_path, monkeypatch):
    repo, remote, case, _ = snapshot
    first = publish(repo)
    first_index = publisher.Git(repo).load_json(
        first["artifacts_commit"], publisher.ARTIFACT_INDEX
    )
    root_before = first_index["groups"]["_root"]

    (case / "note.md").write_text("incremental note")
    cache = case / ("a" * 40 + ".json")
    cache.write_text("incremental cache")
    command("add", ".", cwd=repo)
    command("commit", "-m", "incremental case update", cwd=repo)
    relative_case = case.relative_to(repo).as_posix()
    dirty = tmp_path / "dirty.json"
    dirty.write_text(
        '{"schema_version":1,"entries":['
        f'{{"path":"{relative_case}","generation":"g","active":false}}'
        "]}\n"
    )

    original = publisher.tree_records

    def scoped_records(git, snapshot, paths=None):
        assert paths, "incremental publication must not inventory the full tree"
        return original(git, snapshot, paths=paths)

    monkeypatch.setattr(publisher, "tree_records", scoped_records)
    second = publish(repo, changed_paths_file=dirty)

    assert command(
        "show",
        "four-pass-v6:" + str((case / "note.md").relative_to(repo)),
        cwd=remote,
    ) == "incremental note"
    second_index = publisher.Git(repo).load_json(
        second["artifacts_commit"], publisher.ARTIFACT_INDEX
    )
    assert second_index["groups"]["_root"] == root_before
    assert second_index["groups"][publisher.case_group(str(cache.relative_to(repo)))][
        "digest"
    ] != first_index["groups"][publisher.case_group(str(cache.relative_to(repo)))][
        "digest"
    ]


def test_deferred_artifacts_publish_primary_without_touching_archive_branch(
    snapshot,
    tmp_path,
    monkeypatch,
):
    repo, remote, case, _ = snapshot
    metadata = publish(repo, defer_artifacts=True)
    assert metadata["artifacts_complete"] is False
    assert command("branch", "--list", "four-pass-v6-artifacts", cwd=remote) == ""
    first_main = command("rev-parse", "four-pass-v6", cwd=remote)

    (case / "note.md").write_text("deferred incremental note")
    command("add", ".", cwd=repo)
    command("commit", "-m", "deferred primary update", cwd=repo)
    relative_case = case.relative_to(repo).as_posix()
    dirty = tmp_path / "deferred-dirty.json"
    dirty.write_text(
        '{"schema_version":1,"entries":['
        f'{{"path":"{relative_case}","generation":"g","active":false}}'
        "]}\n"
    )
    original = publisher.tree_records

    def scoped_records(git, source, paths=None):
        if source == command("rev-parse", "HEAD", cwd=repo):
            assert paths, "deferred checkpoint must remain incremental"
        return original(git, source, paths=paths)

    monkeypatch.setattr(publisher, "tree_records", scoped_records)
    updated = publish(repo, defer_artifacts=True, changed_paths_file=dirty)

    assert updated["artifacts_complete"] is False
    assert command("rev-parse", "four-pass-v6", cwd=remote) != first_main
    assert command(
        "show",
        "four-pass-v6:" + str((case / "note.md").relative_to(repo)),
        cwd=remote,
    ) == "deferred incremental note"


def test_incremental_publication_falls_back_for_non_case_changes(
    snapshot, tmp_path, monkeypatch
):
    repo, remote, _case, _ = snapshot
    publish(repo)
    (repo / "run-state.json").write_text('{"retry":2}')
    command("add", ".", cwd=repo)
    command("commit", "-m", "operational state update", cwd=repo)
    dirty = tmp_path / "dirty.json"
    dirty.write_text('{"schema_version":1,"entries":[]}\n')
    calls = []
    original = publisher.inventory

    def record_inventory(
        git, source, directory, paths=None, primary_prefix=""
    ):
        calls.append(paths)
        return original(
            git,
            source,
            directory,
            paths=paths,
            primary_prefix=primary_prefix,
        )

    monkeypatch.setattr(publisher, "inventory", record_inventory)
    metadata = publish(repo, changed_paths_file=dirty)

    assert calls == [None]
    index = publisher.Git(repo).load_json(
        metadata["artifacts_commit"], publisher.ARTIFACT_INDEX
    )
    restored = tmp_path / "restored-root"
    publisher.restore_artifacts(repo, metadata["artifacts_commit"], restored)
    assert (restored / "run-state.json").read_text() == '{"retry":2}'
    assert index["source_snapshot"] == command("rev-parse", "HEAD", cwd=repo)


def test_incremental_empty_commit_does_not_inventory_full_tree(
    snapshot, tmp_path, monkeypatch
):
    repo, _remote, _case, _ = snapshot
    publish(repo)
    command("commit", "--allow-empty", "-m", "metadata-only checkpoint", cwd=repo)
    dirty = tmp_path / "dirty.json"
    dirty.write_text('{"schema_version":1,"entries":[]}\n')

    monkeypatch.setattr(
        publisher,
        "tree_records",
        lambda *_args, **_kwargs: pytest.fail("must not inventory an empty delta"),
    )

    metadata = publish(repo, changed_paths_file=dirty)
    assert metadata["source_snapshot"] == command("rev-parse", "HEAD", cwd=repo)


def test_fresh_single_branch_clone_restores_resume_files(snapshot, tmp_path):
    repo, remote, case, _ = snapshot
    metadata = publish(repo)
    clone = tmp_path / "clone"
    command("clone", "--single-branch", "--branch", "four-pass-v6", str(remote), str(clone))
    cached = clone / (case / ("a" * 40 + ".json")).relative_to(repo)
    assert not cached.exists()
    publisher.prepare_source(clone, "four-pass-v6", "four-pass-v6-artifacts")
    assert cached.read_text() == '{"text":"cached"}'
    assert command("config", "--get", "ingestion.restoredArtifacts", cwd=clone) == metadata["artifacts_commit"]
    publisher.prepare_source(clone, "four-pass-v6", "four-pass-v6-artifacts")


def test_existing_local_continuation_does_not_merge_projection(snapshot):
    repo, _, _, _ = snapshot
    head = command("rev-parse", "HEAD", cwd=repo)
    publish(repo)
    publisher.prepare_source(repo, "four-pass-v6", "four-pass-v6-artifacts")
    assert command("rev-parse", "HEAD", cwd=repo) == head


def test_prepare_allows_interrupted_migration_with_unborn_head(snapshot, tmp_path):
    repo, remote, _, _ = snapshot
    publish(repo, defer_artifacts=True)
    interrupted = tmp_path / "interrupted"
    command("init", "--initial-branch=main", str(interrupted))
    command("remote", "add", "origin", str(remote), cwd=interrupted)

    publisher.prepare_source(
        interrupted,
        "four-pass-v6",
        "four-pass-v6-artifacts",
    )

    result = subprocess.run(
        ["git", "rev-parse", "--verify", "HEAD"],
        cwd=interrupted,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
    )
    assert result.returncode != 0


def test_prefixed_worktree_publishes_flat_primary_and_keeps_artifacts_prefixed(
    snapshot,
):
    repo, remote, case, _ = snapshot
    prefix = "relation_hierarchy_v1"
    internal_root = repo / prefix
    internal_root.mkdir()
    (repo / "benchmark").replace(internal_root / "benchmark")
    command("add", "-A", cwd=repo)
    command("commit", "-m", "add internal corpus prefix", cwd=repo)
    internal_case = internal_root / case.relative_to(repo)

    metadata = publish(repo, primary_prefix=prefix)

    names = command(
        "ls-tree", "-r", "--name-only", "four-pass-v6", cwd=remote
    ).splitlines()
    assert "benchmark/data/tag_graph/provider/model/case1/note.md" in names
    assert not any(name.startswith(prefix + "/") for name in names)
    assert metadata["layout"] == publisher.FLAT_PRIMARY_LAYOUT
    assert metadata["source_prefix"] == prefix
    index = publisher.Git(repo).load_json(
        metadata["artifacts_commit"], publisher.ARTIFACT_INDEX
    )
    assert publisher.case_group(str(internal_case.relative_to(repo))) in index["groups"]


def test_rebuild_source_snapshot_uses_published_primary_without_worktree_scan(
    snapshot,
    tmp_path,
    monkeypatch,
):
    repo, remote, case, _ = snapshot
    prefix = "relation_hierarchy_v1"
    internal_root = repo / prefix
    internal_root.mkdir()
    (repo / "benchmark").replace(internal_root / "benchmark")
    command("add", "-A", cwd=repo)
    command("commit", "-m", "add internal corpus prefix", cwd=repo)
    publish(repo, primary_prefix=prefix, defer_artifacts=True)

    rebuilt = tmp_path / "rebuilt"
    command("init", "--initial-branch=main", str(rebuilt))
    command("config", "user.name", "test", cwd=rebuilt)
    command("config", "user.email", "test@example.com", cwd=rebuilt)
    command("remote", "add", "origin", str(remote), cwd=rebuilt)
    (rebuilt / ".gitignore").write_text("**/.ingestion_audit/\n**/*.failed-*.txt\n")

    monkeypatch.setattr(
        publisher,
        "Index",
        lambda *_args, **_kwargs: pytest.fail("must reuse durable primary trees"),
    )
    rebuilt_commit = publisher.rebuild_source_snapshot(
        rebuilt,
        "four-pass-v6",
        primary_prefix=prefix,
    )
    monkeypatch.undo()

    assert command("rev-list", "--count", "HEAD", cwd=rebuilt) == "1"
    assert command("rev-parse", "HEAD", cwd=rebuilt) == rebuilt_commit
    names = command("ls-tree", "-r", "--name-only", "HEAD", cwd=rebuilt).splitlines()
    expected_note = f"{prefix}/{case.relative_to(repo).as_posix()}/note.md"
    assert expected_note in names
    assert ".gitignore" in names
    assert not any(name.endswith(".failed-1.txt") for name in names)
    assert not any(name.endswith("a" * 40 + ".json") for name in names)

    metadata = publisher.adopt_rebuilt_source_snapshot(
        rebuilt,
        "four-pass-v6",
        "four-pass-v6-artifacts",
        primary_prefix=prefix,
    )
    assert metadata["source_snapshot"] == rebuilt_commit
    published = publisher.Git(rebuilt).load_json(
        command("rev-parse", "four-pass-v6", cwd=remote),
        publisher.PRIMARY_INDEX,
    )
    assert published["source_snapshot"] == rebuilt_commit


def test_fresh_flat_primary_clone_materializes_internal_prefix_before_restore(
    snapshot,
    tmp_path,
):
    repo, remote, case, _ = snapshot
    prefix = "relation_hierarchy_v1"
    internal_root = repo / prefix
    internal_root.mkdir()
    (repo / "benchmark").replace(internal_root / "benchmark")
    command("add", "-A", cwd=repo)
    command("commit", "-m", "add internal corpus prefix", cwd=repo)
    internal_case = internal_root / case.relative_to(repo)
    metadata = publish(repo, primary_prefix=prefix)

    clone = tmp_path / "flat-clone"
    command(
        "clone",
        "--single-branch",
        "--branch",
        "four-pass-v6",
        str(remote),
        str(clone),
    )
    assert (clone / "benchmark").is_dir()

    publisher.prepare_source(
        clone,
        "four-pass-v6",
        "four-pass-v6-artifacts",
        primary_prefix=prefix,
    )

    relative_case = internal_case.relative_to(repo)
    assert not (clone / "benchmark").exists()
    assert (clone / relative_case / "note.md").read_text() == "latest note body"
    assert (clone / relative_case / ("a" * 40 + ".json")).read_text() == (
        '{"text":"cached"}'
    )
    assert command(
        "config", "--get", "ingestion.restoredArtifacts", cwd=clone
    ) == metadata["artifacts_commit"]


def test_restore_refuses_overwriting_changed_files(snapshot, tmp_path):
    repo, _, case, _ = snapshot
    metadata = publish(repo)
    destination = tmp_path / "restore"
    target = destination / (case / ("a" * 40 + ".json")).relative_to(repo)
    target.parent.mkdir(parents=True)
    target.write_text("newer work")
    with pytest.raises(ValueError, match="Refusing to overwrite"):
        publisher.restore_artifacts(repo, metadata["artifacts_commit"], destination)
    assert target.read_text() == "newer work"


@pytest.mark.parametrize("path", ["../file", "/absolute", "case/.git/config"])
def test_unsafe_archive_paths_are_rejected(path):
    with pytest.raises(ValueError, match="Unsafe"):
        publisher.safe_path(path)


def test_incomplete_snapshot_cannot_be_restored(snapshot, tmp_path):
    repo, _, _, _ = snapshot
    git = publisher.Git(repo)
    with publisher.tempfile.TemporaryDirectory() as temporary:
        index = publisher.Index(git, Path(temporary) / "index")
        index.json(publisher.ARTIFACT_INDEX, {"layout": publisher.LAYOUT, "complete": False})
        commit = git.text("commit-tree", index.tree(), data=b"incomplete\n")
    with pytest.raises(ValueError, match="Only complete"):
        publisher.restore_artifacts(repo, commit, tmp_path / "restore")


def test_explicit_groups_can_be_recovered_from_incomplete_snapshot(snapshot, tmp_path):
    repo, _, case, _ = snapshot
    metadata = publish(repo)
    git = publisher.Git(repo)
    complete_commit = metadata["artifacts_commit"]
    artifact_index = git.load_json(complete_commit, publisher.ARTIFACT_INDEX)
    artifact_index["complete"] = False
    with publisher.tempfile.TemporaryDirectory() as temporary:
        index = publisher.Index(
            git,
            Path(temporary) / "index",
            base=complete_commit,
        )
        index.json(publisher.ARTIFACT_INDEX, artifact_index)
        incomplete_commit = git.text(
            "commit-tree",
            index.tree(),
            data=b"interrupted artifact publication\n",
        )

    destination = tmp_path / "partial-restore"
    group = publisher.case_group(str((case / "artifact.json").relative_to(repo)))
    publisher.restore_available_artifact_groups(
        repo,
        incomplete_commit,
        destination,
        [group],
    )

    assert (
        destination / case.relative_to(repo) / ("a" * 40 + ".json")
    ).read_text() == '{"text":"cached"}'
    assert not (destination / "run-state.json").exists()
    with pytest.raises(ValueError, match="Only complete"):
        publisher.restore_artifacts(repo, incomplete_commit, tmp_path / "full-restore")


def test_partial_recovery_requires_matching_explicit_group(snapshot, tmp_path):
    repo, _, _, _ = snapshot
    metadata = publish(repo)
    with pytest.raises(ValueError, match="No indexed artifact groups"):
        publisher.restore_available_artifact_groups(
            repo,
            metadata["artifacts_commit"],
            tmp_path / "restore",
            ["missing/benchmark/tag_graph/provider/model/case"],
        )


def test_incremental_archive_batches_can_resume_after_network_failure(snapshot, monkeypatch):
    repo, remote, _, _ = snapshot
    monkeypatch.setattr(publisher, "UPLOAD_BATCH", 1)
    original = publisher.Git.publish
    attempts = 0

    def flaky(self, branch, tree, parent, label):
        nonlocal attempts
        if branch == "four-pass-v6-artifacts":
            attempts += 1
            if attempts == 2:
                raise RuntimeError("simulated network failure")
        return original(self, branch, tree, parent, label)

    monkeypatch.setattr(publisher.Git, "publish", flaky)
    with pytest.raises(RuntimeError, match="simulated network"):
        publish(repo)
    partial = publisher.Git(repo).load_json(command("rev-parse", "four-pass-v6-artifacts", cwd=remote), publisher.ARTIFACT_INDEX)
    assert partial and not partial["complete"]
    monkeypatch.setattr(publisher.Git, "publish", original)
    assert publish(repo)["artifacts_complete"]


@pytest.mark.skipif(shutil.which("git-lfs") is None, reason="Git LFS not installed")
def test_lfs_archives_upload_and_restore(snapshot, tmp_path):
    repo, _, case, _ = snapshot
    metadata = publish(repo, use_lfs=True)
    index = publisher.Git(repo).load_json(metadata["artifacts_commit"], publisher.ARTIFACT_INDEX)
    part = next(iter(index["groups"].values()))["parts"][0]
    assert publisher.Git(repo).run("cat-file", "blob", part["blob_oid"]).startswith(b"version https://git-lfs.github.com/spec/v1")
    destination = tmp_path / "lfs-restore"
    publisher.restore_artifacts(repo, metadata["artifacts_commit"], destination)
    assert (destination / (case / ("a" * 40 + ".json")).relative_to(repo)).read_text() == '{"text":"cached"}'


def test_shell_checkpoint_and_prepare_use_split_layout(snapshot, tmp_path):
    repo, remote, case, _ = snapshot
    sync = Path(__file__).resolve().parents[2] / "deploy/ingestion/repository-sync.sh"
    environment = dict(os.environ, DATA_REPO_ROOT=str(repo), DATA_REPO_BRANCH="four-pass-v6",
                       DATA_REPO_PUBLICATION_LAYOUT=publisher.LAYOUT,
                       DATA_REPO_ARTIFACTS_BRANCH="four-pass-v6-artifacts",
                       DATA_REPO_LOCK_FILE=str(tmp_path / "lock"), DATA_REPO_INSTALL_LFS="false")
    # macOS lacks flock; this single-process fixture needs no competing writer.
    wrapper = 'flock() { return 0; }; source "$1"; repository_checkpoint periodic test; refresh_repository_checkout'
    subprocess.run(["bash", "-c", wrapper, "test", str(sync)], env=environment, check=True, capture_output=True)
    names = command("ls-tree", "-r", "--name-only", "four-pass-v6", cwd=remote)
    assert ".ingestion_audit/" not in names
    assert (case / ("a" * 40 + ".json")).exists()
