#!/usr/bin/env python3
"""Publish portable ingestion snapshots without exposing millions of cache files.

Creates fast-forward publication commits, never checks out a branch, changes
source HEAD, or removes working files. Call under the repository checkpoint lock.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import subprocess
import tarfile
import tempfile
from datetime import datetime, timezone

LAYOUT = "split_archives_v1"
FLAT_PRIMARY_LAYOUT = "flat_benchmarks_v1"
PRIMARY_INDEX = "publication.json"
ARTIFACT_INDEX = "publication-index.json"
CHUNK_BYTES = 4 * 1024 * 1024
MAX_ARCHIVE_BYTES = 8 * 1024 * 1024
UPLOAD_BATCH = 16
AUTH_HELPER = '!f() { if [ "$1" = get ]; then echo "username=__token__"; echo "password=$HF_TOKEN"; fi; }; f'


def log(message):
    print(f"{datetime.now(timezone.utc).isoformat()} [PUBLICATION] {message}", flush=True)


def safe_path(name: str) -> str:
    path = PurePosixPath(name)
    if not name or path.is_absolute() or any(p in ("..", ".git") for p in path.parts):
        raise ValueError(f"Unsafe archive path: {name!r}")
    return name


def normalize_primary_prefix(prefix: str | None) -> str:
    if prefix is None or not prefix.strip().strip("/"):
        return ""
    return safe_path(prefix.strip().strip("/"))


def primary_layout(primary_prefix: str) -> str:
    return FLAT_PRIMARY_LAYOUT if primary_prefix else LAYOUT


def project_primary_name(name: str, primary_prefix: str) -> str:
    """Map an internal primary path to its published path."""

    if not primary_prefix:
        return name
    parts = PurePosixPath(name).parts
    prefix_parts = PurePosixPath(primary_prefix).parts
    if parts[:len(prefix_parts)] != prefix_parts:
        raise ValueError(
            f"Primary path is outside configured publication prefix "
            f"{primary_prefix!r}: {name!r}"
        )
    projected = parts[len(prefix_parts):]
    if not projected:
        raise ValueError(f"Cannot publish the prefix directory itself: {name!r}")
    return "/".join(projected)


def primary_metadata_matches(metadata, primary_prefix: str) -> bool:
    if not metadata or metadata.get("layout") != primary_layout(primary_prefix):
        return False
    return normalize_primary_prefix(metadata.get("source_prefix")) == primary_prefix


def case_group(name: str) -> str:
    parts = PurePosixPath(name).parts
    if "tag_graph" in parts:
        index = parts.index("tag_graph")
        if len(parts) > index + 4:
            return "/".join(parts[:index + 4])
    return "_root"


def is_primary(name: str) -> bool:
    group = case_group(name)
    # Notes and ontologies are immediate case files, not Markdown diagnostics.
    if group == "_root" or str(PurePosixPath(name).parent) != group:
        return False
    return name.endswith(".md") or PurePosixPath(name).name == "ingestion_manifest.json"


def fingerprint_record(mode, oid, name):
    return f"{mode} {oid}\t{name}\0".encode()


class Git:
    def __init__(self, repo: Path):
        self.repo = repo.resolve()

    def command(self, *args, auth=False):
        command = ["git", "-c", "gc.auto=0", "-c", "maintenance.auto=false", "-C", str(self.repo)]
        if auth:
            command += ["-c", "credential.helper=", "-c", f"credential.helper={AUTH_HELPER}"]
        return command + list(args)

    def run(self, *args, data=None, env=None, auth=False):
        return subprocess.run(self.command(*args, auth=auth), input=data, stdout=subprocess.PIPE,
                              check=True, env=env).stdout

    def text(self, *args, **kwargs):
        return self.run(*args, **kwargs).decode().strip()

    def _object_exists(self, spec):
        environment = dict(os.environ, GIT_NO_LAZY_FETCH="1")
        return subprocess.run(
            self.command("cat-file", "-e", spec),
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            env=environment,
        ).returncode == 0

    def _path_object_missing(self, commit, name):
        environment = dict(os.environ, GIT_NO_LAZY_FETCH="1")
        result = subprocess.run(
            self.command("rev-parse", "--verify", f"{commit}:{name}"),
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            env=environment,
        )
        if result.returncode != 0:
            return False  # The path genuinely is not present at this tip.
        return not self._object_exists(result.stdout.decode().strip())

    def _import_remote_tip(self, branch, expected_oid, required_paths):
        remote = self.text("remote", "get-url", "origin")
        with tempfile.TemporaryDirectory(prefix="ingestion-remote-tip-") as raw_directory:
            directory = Path(raw_directory)
            subprocess.run(
                ["git", "init", "--bare", "--quiet", str(directory)],
                check=True,
            )
            scratch = Git(directory)
            scratch.run("remote", "add", "origin", remote)
            target = f"+refs/heads/{branch}:refs/remotes/origin/{branch}"
            scratch.run(
                "-c", "protocol.version=1", "fetch", "--depth=1", "--no-tags",
                "--filter=blob:none", "origin", target, auth=True,
            )
            oid = scratch.text("rev-parse", f"refs/remotes/origin/{branch}")
            if oid != expected_oid:
                raise RuntimeError(f"Remote {branch} changed while its snapshot was fetched")
            materialized_paths = []
            for name in required_paths:
                # Materialize only publication metadata. Tree objects already
                # arrived in the blobless fetch and data blobs stay remote.
                if scratch.text("ls-tree", "--name-only", oid, "--", name):
                    scratch.run("show", f"{oid}:{name}", auth=True)
                    materialized_paths.append(name)

            source_objects = directory / "objects"
            destination_objects = self.repo / ".git" / "objects"
            for source in source_objects.rglob("*"):
                if not source.is_file():
                    continue
                destination = destination_objects / source.relative_to(source_objects)
                if destination.exists():
                    continue
                destination.parent.mkdir(parents=True, exist_ok=True)
                incoming = destination.with_name(
                    f".{destination.name}.incoming-{os.getpid()}"
                )
                shutil.copyfile(source, incoming)
                os.replace(incoming, destination)
        if not self._object_exists(f"{oid}^{{commit}}"):
            raise RuntimeError(f"Imported remote {branch} commit is unavailable")
        for name in materialized_paths:
            if not self._object_exists(f"{oid}:{name}"):
                raise RuntimeError(f"Imported remote metadata is unavailable: {name}")
        self.run("update-ref", f"refs/remotes/origin/{branch}", oid)
        # The metadata-only fetch is intentionally depth one. Record that
        # boundary in the destination repository so a subsequent fast-forward
        # push does not try to walk unavailable historical parents that the
        # remote already owns.
        git_directory = Path(self.text("rev-parse", "--git-dir"))
        if not git_directory.is_absolute():
            git_directory = self.repo / git_directory
        shallow = git_directory / "shallow"
        known = set(shallow.read_text().splitlines()) if shallow.exists() else set()
        if oid not in known:
            with shallow.open("a", encoding="utf-8") as stream:
                stream.write(oid + "\n")
        log(f"Imported metadata-only remote tip for {branch}: {oid[:12]}")
        return oid

    def remote_tip(self, branch, required_paths=()):
        output = self.text("ls-remote", "--heads", "origin", f"refs/heads/{branch}", auth=True)
        if not output:
            return None
        oid = output.split()[0]
        if not self._object_exists(f"{oid}^{{commit}}") or any(
            self._path_object_missing(oid, name) for name in required_paths
        ):
            return self._import_remote_tip(branch, oid, tuple(required_paths))
        self.run("update-ref", f"refs/remotes/origin/{branch}", oid)
        return oid

    def load_json(self, commit, name):
        if commit is None:
            return None
        result = subprocess.run(self.command("show", f"{commit}:{name}"),
                                stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        return json.loads(result.stdout) if result.returncode == 0 else None

    def blob(self, data):
        return self.text("hash-object", "-w", "--stdin", data=data)

    def publish(self, branch, tree, parent, label):
        if parent and self.text("rev-parse", f"{parent}^{{tree}}") == tree:
            return parent
        args = ["commit-tree", tree]
        if parent:
            args += ["-p", parent]
        commit = self.text(*args, data=(label + "\n").encode())
        # Keep generated commits reachable locally even if the network fails.
        self.run("update-ref", f"refs/ingestion-publication/{branch}", commit)
        log(f"Pushing {branch}: {commit[:12]}")
        self.run("push", "origin", f"{commit}:refs/heads/{branch}", auth=True)
        if self.remote_tip(branch) != commit:
            raise RuntimeError(f"Remote verification failed for {branch}")
        return commit


class Index:
    def __init__(self, git: Git, path: Path, base=None):
        self.git = git
        self.env = dict(os.environ, GIT_INDEX_FILE=str(path))
        git.run("read-tree", base or "--empty", env=self.env)

    def add(self, entries):
        records = b"".join(f"{mode} {oid}\t{name}\0".encode() for mode, oid, name in entries)
        if records:
            self.git.run("update-index", "-z", "--index-info", data=records, env=self.env)

    def json(self, name, value):
        oid = self.git.blob((json.dumps(value, sort_keys=True, indent=2) + "\n").encode())
        self.add([("100644", oid, name)])

    def tree(self):
        return self.git.text("write-tree", env=self.env)


def tree_records(git, snapshot, paths=None):
    arguments = ["ls-tree", "-r", "-z", snapshot]
    if paths:
        arguments.extend(["--", *paths])
    process = subprocess.Popen(git.command(*arguments), stdout=subprocess.PIPE)
    buffer = b""
    try:
        while chunk := process.stdout.read(1024 * 1024):
            records = (buffer + chunk).split(b"\0")
            buffer = records.pop()
            for record in records:
                header, name = record.split(b"\t", 1)
                mode, kind, oid = header.decode().split()
                if kind != "blob" or mode not in ("100644", "100755"):
                    raise ValueError(f"Unsupported snapshot entry: {name!r} ({mode})")
                yield mode, oid, safe_path(name.decode())
        if buffer or process.wait() != 0:
            raise RuntimeError("Incomplete snapshot inventory")
    finally:
        process.stdout.close()
        if process.poll() is None:
            process.terminate()
        process.wait()


def root_tree_records(git, snapshot):
    """Return root tree entries without requiring descendant blobs."""

    entries = []
    for record in git.run("ls-tree", "-z", snapshot).split(b"\0"):
        if not record:
            continue
        header, raw_name = record.split(b"\t", 1)
        mode, kind, oid = header.decode().split()
        entries.append((mode, kind, oid, safe_path(raw_name.decode())))
    return entries


def write_missing_tree(git, entries):
    """Write a tree while allowing blobs already durable only on the remote."""

    data = b"".join(
        f"{mode} {kind} {oid}\t{name}\0".encode()
        for mode, kind, oid, name in entries
    )
    return git.text("mktree", "--missing", "-z", data=data)


def inventory(git, snapshot, directory, paths=None, primary_prefix=""):
    primary = []
    groups = {}
    output = None
    active = None
    try:
        for mode, oid, name in tree_records(git, snapshot, paths=paths):
            if name in (PRIMARY_INDEX, ARTIFACT_INDEX):
                continue  # Publication metadata is regenerated, not ingestion work.
            if is_primary(name):
                primary.append(
                    (mode, oid, project_primary_name(name, primary_prefix))
                )
                continue
            group = case_group(name)
            if group not in groups:
                groups[group] = {"path": directory / f"group-{len(groups)}.jsonl",
                                 "hash": hashlib.sha256(), "files": 0}
            info = groups[group]
            if active != group:
                if output:
                    output.close()
                output = info["path"].open("a")
                active = group
            output.write(json.dumps([mode, oid, name]) + "\n")
            info["hash"].update(fingerprint_record(mode, oid, name))
            info["files"] += 1
    finally:
        if output:
            output.close()
    for info in groups.values():
        info["digest"] = info.pop("hash").hexdigest()
    return primary, groups


def changed_case_groups(snapshot_path):
    """Return safe case-group paths captured by a dirty-journal snapshot."""

    if snapshot_path is None:
        return set()
    payload = json.loads(Path(snapshot_path).read_text(encoding="utf-8"))
    if payload.get("schema_version") != 1 or not isinstance(payload.get("entries"), list):
        raise ValueError("Invalid dirty-path snapshot")
    groups = set()
    for entry in payload["entries"]:
        if not isinstance(entry, dict):
            raise ValueError("Invalid dirty-path snapshot entry")
        name = safe_path(str(entry.get("path", "")))
        parts = PurePosixPath(name).parts
        if "tag_graph" not in parts:
            continue
        index = parts.index("tag_graph")
        if len(parts) < index + 4:
            continue
        groups.add("/".join(parts[:index + 4]))
    return groups


def changed_groups_since(git, earlier, later):
    """Return changed case groups and whether other tracked paths changed."""

    if not earlier or earlier == later:
        return set(), False
    # A deliberately rebuilt single-root source repository does not retain the
    # superseded source commit referenced by older publication metadata. That
    # is a full-publication condition, not an error requiring old history.
    if not git._object_exists(f"{earlier}^{{commit}}"):
        return set(), True
    result = git.run("diff", "--name-only", "-z", earlier, later)
    groups = set()
    other_changes = False
    for raw_name in result.split(b"\0"):
        if not raw_name:
            continue
        name = safe_path(raw_name.decode())
        parts = PurePosixPath(name).parts
        if "tag_graph" not in parts:
            other_changes = True
            continue
        index = parts.index("tag_graph")
        if len(parts) >= index + 5:
            groups.add("/".join(parts[:index + 4]))
        else:
            other_changes = True
    return groups, other_changes


class Blobs:
    def __init__(self, git):
        self.process = subprocess.Popen(git.command("cat-file", "--batch"),
                                        stdin=subprocess.PIPE, stdout=subprocess.PIPE)

    def open(self, oid):
        self.process.stdin.write((oid + "\n").encode())
        self.process.stdin.flush()
        header = self.process.stdout.readline().decode().split()
        if len(header) != 3 or header[0] != oid or header[1] != "blob":
            raise RuntimeError(f"Missing archive source blob: {oid}")
        return int(header[2]), self.process.stdout

    def finish(self):
        if self.process.stdout.read(1) != b"\n":
            raise RuntimeError("Incomplete archive source blob")

    def close(self, check=True):
        self.process.stdin.close()
        self.process.stdout.close()
        if self.process.wait() != 0 and check:
            raise RuntimeError("Blob reader failed")


def make_archives(git, blobs, group, info, directory, chunk_bytes=CHUNK_BYTES, use_lfs=False):
    parts = []
    archive = compressed = raw = None
    size = count = 0
    filename = directory / "archive.tar.gz"

    def close_part():
        nonlocal archive, compressed, raw, size, count
        if archive is None:
            return
        archive.close()
        compressed.close()
        raw.close()
        if filename.stat().st_size > MAX_ARCHIVE_BYTES:
            raise ValueError(f"Archive for {group} exceeds safe Git upload size; use smaller chunks or LFS")
        with filename.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        name = f"archives/{group}/part-{len(parts):05d}.tar.gz"
        if use_lfs:
            with filename.open("rb") as stream:
                pointer = subprocess.run(git.command("lfs", "clean", "--", name),
                                         stdin=stream, stdout=subprocess.PIPE, check=True).stdout
            oid = git.blob(pointer)
        else:
            oid = git.text("hash-object", "-w", str(filename))
        parts.append({"path": name, "blob_oid": oid, "sha256": digest,
                      "bytes": filename.stat().st_size, "files": count,
                      "storage": "lfs" if use_lfs else "git"})
        archive = compressed = raw = None
        size = count = 0

    try:
        with info["path"].open() as records:
            for line in records:
                mode, oid, name = json.loads(line)
                length, stream = blobs.open(oid)
                if archive is not None and size + length + 2048 > chunk_bytes:
                    close_part()
                if archive is None:
                    raw = filename.open("wb")
                    compressed = gzip.GzipFile(filename="", fileobj=raw, mode="wb", compresslevel=1, mtime=0)
                    archive = tarfile.open(fileobj=compressed, mode="w|", format=tarfile.PAX_FORMAT)
                member = tarfile.TarInfo(name)
                member.size = length
                member.mode = 0o755 if mode == "100755" else 0o644
                member.mtime = 0
                archive.addfile(member, stream)
                blobs.finish()
                size += length + 2048
                count += 1
        close_part()
    finally:
        if archive:
            archive.close()
        if compressed:
            compressed.close()
        if raw:
            raw.close()
    return {"digest": info["digest"], "files": info["files"], "parts": parts}


def publish_incremental_snapshot(
    *,
    git,
    source,
    primary_branch,
    artifacts_branch,
    primary_parent,
    artifacts_parent,
    prior_primary,
    previous,
    groups_to_update,
    directory,
    chunk_bytes,
    use_lfs,
    primary_prefix,
    defer_artifacts=False,
):
    """Update only case groups known to have changed since publication."""

    selected = sorted(groups_to_update)
    if selected:
        primary_entries, groups = inventory(
            git,
            source,
            directory,
            paths=selected,
            primary_prefix=primary_prefix,
        )
        published_paths = [
            project_primary_name(path, primary_prefix) for path in selected
        ]
        old_primary = [
            entry
            for entry in tree_records(
                git, primary_parent, paths=published_paths
            )
            if is_primary(entry[2])
        ]
    else:
        primary_entries, groups, old_primary = [], {}, []
    primary_index = Index(git, directory / "primary-index", primary_parent)
    primary_index.add(("0", "0" * 40, name) for _mode, _oid, name in old_primary)
    primary_index.add(primary_entries)
    primary_count = (
        int(prior_primary.get("primary_files", 0))
        - len(old_primary)
        + len(primary_entries)
    )
    metadata = {
        "layout": primary_layout(primary_prefix),
        "source_snapshot": source,
        "primary_branch": primary_branch,
        "artifacts_branch": artifacts_branch,
        "primary_files": primary_count,
        "artifacts_complete": False,
        "archive_storage": "lfs" if use_lfs else "git",
        "artifacts_commit": artifacts_parent,
    }
    if primary_prefix:
        metadata["source_prefix"] = primary_prefix
    primary_index.json(PRIMARY_INDEX, metadata)
    primary_parent = git.publish(
        primary_branch,
        primary_index.tree(),
        primary_parent,
        f"Incrementally publish v6 notes from {source}",
    )

    if defer_artifacts:
        log("Deferred auxiliary publication; primary checkpoint is durable")
        return metadata

    artifact_index = Index(
        git, directory / "artifact-index", artifacts_parent
    )
    published_groups = dict(previous.get("groups", {}))
    pending_entries = []
    pending_count = 0
    blobs = Blobs(git)
    finished = False

    def flush(complete):
        nonlocal artifacts_parent, pending_count
        artifact_index.add(pending_entries)
        pending_entries.clear()
        artifact_index.json(
            ARTIFACT_INDEX,
            {
                "layout": LAYOUT,
                "source_snapshot": source,
                "complete": complete,
                "groups": published_groups,
            },
        )
        artifacts_parent = git.publish(
            artifacts_branch,
            artifact_index.tree(),
            artifacts_parent,
            f"Incrementally archive v6 artifacts from {source}; complete={complete}",
        )
        pending_count = 0

    try:
        for group in selected:
            old = published_groups.get(group)
            info = groups.get(group)
            if old and info and old.get("digest") == info["digest"]:
                continue
            for part in (old or {}).get("parts", []):
                pending_entries.append(("0", "0" * 40, safe_path(part["path"])))
            if info is None:
                published_groups.pop(group, None)
            else:
                log(f"Incrementally archiving {group}: {info['files']} files")
                result = make_archives(
                    git,
                    blobs,
                    group,
                    info,
                    directory,
                    chunk_bytes,
                    use_lfs=use_lfs,
                )
                for part in result["parts"]:
                    pending_entries.append(
                        ("100644", part["blob_oid"], part["path"])
                    )
                published_groups[group] = result
                pending_count += len(result["parts"])
            if pending_count >= UPLOAD_BATCH:
                flush(False)
        flush(True)
        finished = True
    finally:
        blobs.close(check=finished)

    metadata.update(artifacts_complete=True, artifacts_commit=artifacts_parent)
    primary_index.json(PRIMARY_INDEX, metadata)
    git.publish(
        primary_branch,
        primary_index.tree(),
        primary_parent,
        f"Verify incremental v6 artifact backup from {source}",
    )
    return metadata


def publish_snapshot(
    repo,
    primary_branch,
    artifacts_branch,
    chunk_bytes=CHUNK_BYTES,
    use_lfs=False,
    allow_empty=False,
    changed_paths_file=None,
    primary_prefix="",
    defer_artifacts=False,
):
    primary_prefix = normalize_primary_prefix(primary_prefix)
    git = Git(Path(repo))
    for branch in (primary_branch, artifacts_branch):
        git.run("check-ref-format", f"refs/heads/{branch}")
    if primary_branch == artifacts_branch:
        raise ValueError("Publication branches must differ")
    if use_lfs:
        git.run("lfs", "install", "--local")
    source = git.text("rev-parse", "HEAD")
    primary_parent = git.remote_tip(primary_branch, required_paths=(PRIMARY_INDEX,))
    artifacts_parent = git.remote_tip(artifacts_branch, required_paths=(ARTIFACT_INDEX,))
    previous = git.load_json(artifacts_parent, ARTIFACT_INDEX)
    if artifacts_parent and (not previous or previous.get("layout") != LAYOUT):
        raise ValueError("Artifacts branch is occupied by an incompatible publication")
    prior_primary = git.load_json(primary_parent, PRIMARY_INDEX)
    if (previous and previous.get("complete") and previous.get("source_snapshot") == source
            and primary_metadata_matches(prior_primary, primary_prefix)
            and prior_primary.get("artifacts_commit") == artifacts_parent
            and prior_primary.get("source_snapshot") == source
            and prior_primary.get("archive_storage") == ("lfs" if use_lfs else "git")):
        log("Both publication branches already contain this snapshot")
        return prior_primary
    with tempfile.TemporaryDirectory(prefix="ingestion-publication-") as temporary:
        directory = Path(temporary)
        journal_groups = changed_case_groups(changed_paths_file)
        historical_groups, other_historical_changes = changed_groups_since(
            git,
            (prior_primary or {}).get("source_snapshot"),
            source,
        )
        incremental_groups = journal_groups | historical_groups
        primary_can_increment = bool(
            changed_paths_file
            and primary_parent
            and prior_primary
            and primary_metadata_matches(prior_primary, primary_prefix)
            and prior_primary.get("archive_storage")
            == ("lfs" if use_lfs else "git")
            and not other_historical_changes
        )
        can_increment = bool(
            primary_can_increment
            and (
                defer_artifacts
                or (
                    artifacts_parent
                    and previous
                    and previous.get("layout") == LAYOUT
                    and previous.get("complete") is True
                    and prior_primary.get("artifacts_complete") is True
                    and prior_primary.get("artifacts_commit") == artifacts_parent
                    and previous.get("source_snapshot")
                    == prior_primary.get("source_snapshot")
                )
            )
        )
        if can_increment:
            log(
                f"Incremental snapshot {source[:12]}: "
                f"{len(incremental_groups)} changed case group(s)"
            )
            metadata = publish_incremental_snapshot(
                git=git,
                source=source,
                primary_branch=primary_branch,
                artifacts_branch=artifacts_branch,
                primary_parent=primary_parent,
                artifacts_parent=artifacts_parent,
                prior_primary=prior_primary,
                previous=previous,
                groups_to_update=incremental_groups,
                directory=directory,
                chunk_bytes=chunk_bytes,
                use_lfs=use_lfs,
                primary_prefix=primary_prefix,
                defer_artifacts=defer_artifacts,
            )
            if git.text("rev-parse", "HEAD") != source:
                raise RuntimeError(
                    "Source HEAD changed during publication; checkpoint lock was not held"
                )
            log("Incremental branches verified; source HEAD and working files unchanged")
            return metadata
        primary_entries, groups = inventory(
            git,
            source,
            directory,
            primary_prefix=primary_prefix,
        )
        if not primary_entries and allow_empty:
            log("No case notes, ontologies, or manifests yet; skipping empty publication")
            return {"empty": True, "source_snapshot": source}
        if not primary_entries:
            raise ValueError("No case notes, ontologies, or manifests found; refusing empty publication")
        if len(primary_entries) >= 1_000_000:
            raise ValueError("Primary projection exceeds Hugging Face file-count limit")
        log(f"Snapshot {source[:12]}: {len(primary_entries)} primary files, "
            f"{sum(g['files'] for g in groups.values())} artifacts in {len(groups)} groups")
        primary_index = Index(git, directory / "primary-index")
        primary_index.add(primary_entries)
        metadata = {"layout": primary_layout(primary_prefix), "source_snapshot": source,
                    "primary_branch": primary_branch, "artifacts_branch": artifacts_branch,
                    "primary_files": len(primary_entries), "artifacts_complete": False,
                    "archive_storage": "lfs" if use_lfs else "git",
                    "artifacts_commit": artifacts_parent}
        if primary_prefix:
            metadata["source_prefix"] = primary_prefix
        primary_index.json(PRIMARY_INDEX, metadata)
        primary_parent = git.publish(primary_branch, primary_index.tree(), primary_parent,
                                     f"Publish v6 notes and ontologies from {source}")
        if defer_artifacts:
            log("Deferred auxiliary publication; primary checkpoint is durable")
            return metadata
        artifact_index = Index(git, directory / "artifact-index", artifacts_parent)
        if use_lfs:
            attributes = git.blob(b"archives/** filter=lfs diff=lfs merge=lfs -text\n")
            artifact_index.add([("100644", attributes, ".gitattributes")])
        published_groups = dict((previous or {}).get("groups", {}))
        pending_entries = []
        pending_count = 0
        blobs = Blobs(git)
        finished = False

        def flush(complete):
            nonlocal artifacts_parent, pending_count
            artifact_index.add(pending_entries)
            pending_entries.clear()
            artifact_index.json(ARTIFACT_INDEX, {"layout": LAYOUT, "source_snapshot": source,
                                                "complete": complete, "groups": published_groups})
            artifacts_parent = git.publish(artifacts_branch, artifact_index.tree(), artifacts_parent,
                                           f"Archive v6 artifacts from {source}; complete={complete}")
            pending_count = 0

        try:
            for group, info in groups.items():
                old = published_groups.get(group)
                if (old and old.get("digest") == info["digest"]
                        and all(p.get("storage", "git") == ("lfs" if use_lfs else "git") for p in old["parts"])):
                    continue
                log(f"Archiving {group}: {info['files']} files")
                result = make_archives(git, blobs, group, info, directory, chunk_bytes, use_lfs=use_lfs)
                for part in (old or {}).get("parts", []):
                    pending_entries.append(("0", "0" * 40, safe_path(part["path"])))
                for part in result["parts"]:
                    pending_entries.append(("100644", part["blob_oid"], part["path"]))
                published_groups[group] = result
                pending_count += len(result["parts"])
                if pending_count >= UPLOAD_BATCH:
                    flush(False)
            # Source deletion affects publication only, never active working files.
            for group in list(published_groups):
                if group not in groups:
                    for part in published_groups.pop(group)["parts"]:
                        pending_entries.append(("0", "0" * 40, safe_path(part["path"])))
            flush(True)
            finished = True
        finally:
            blobs.close(check=finished)
        metadata.update(artifacts_complete=True, artifacts_commit=artifacts_parent)
        primary_index.json(PRIMARY_INDEX, metadata)
        git.publish(primary_branch, primary_index.tree(), primary_parent,
                    f"Verify complete v6 artifact backup from {source}")
        if git.text("rev-parse", "HEAD") != source:
            raise RuntimeError("Source HEAD changed during publication; checkpoint lock was not held")
        log("Both branches verified; source HEAD and working files unchanged")
        return metadata


def _restore_artifact_groups(git, commit, destination, groups, lfs_include=()):
    destination = Path(destination).resolve()
    destination.mkdir(parents=True, exist_ok=True)
    if any(p.get("storage") == "lfs" for g in groups.values() for p in g["parts"]):
        if lfs_include:
            includes = ",".join(f"archives/{prefix}/**" for prefix in lfs_include)
            git.run(
                "lfs", "fetch", f"--include={includes}", "--exclude=", "origin", commit,
                auth=True,
            )
        else:
            git.run("lfs", "fetch", "origin", commit, auth=True)
    with tempfile.TemporaryDirectory(prefix="ingestion-restore-") as temporary:
        archive = Path(temporary) / "part.tar.gz"
        for group, info in groups.items():
            digest = hashlib.sha256()
            count = 0
            for part in info["parts"]:
                safe_path(part["path"])
                with archive.open("wb") as output:
                    subprocess.run(git.command("cat-file", "blob", part["blob_oid"]), stdout=output, check=True)
                if part.get("storage") == "lfs":
                    materialized = archive.with_suffix(".download")
                    with archive.open("rb") as pointer, materialized.open("wb") as output:
                        subprocess.run(git.command("lfs", "smudge", "--", part["path"], auth=True),
                                       stdin=pointer, stdout=output, check=True,
                                       env=dict(os.environ, GIT_LFS_SKIP_SMUDGE=""))
                    materialized.replace(archive)
                with archive.open("rb") as stream:
                    if hashlib.file_digest(stream, "sha256").hexdigest() != part["sha256"]:
                        raise ValueError("Archive checksum mismatch")
                with tarfile.open(archive, "r:gz") as members:
                    for member in members:
                        name = safe_path(member.name)
                        if not member.isfile() or case_group(name) != group or is_primary(name):
                            raise ValueError(f"Unexpected archived entry: {name}")
                        target = destination / name
                        if any(p.is_symlink() for p in (target, *target.parents) if p != destination):
                            raise ValueError("Refusing symlink in restore destination")
                        if not target.resolve().is_relative_to(destination):
                            raise ValueError("Archive path escapes destination")
                        target.parent.mkdir(parents=True, exist_ok=True)
                        blob_hash = hashlib.sha1(f"blob {member.size}\0".encode())
                        with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as output:
                            staged = Path(output.name)
                            try:
                                with members.extractfile(member) as content:
                                    while chunk := content.read(1024 * 1024):
                                        output.write(chunk)
                                        blob_hash.update(chunk)
                                output.flush()
                                if target.exists():
                                    if (target.read_bytes() != staged.read_bytes()
                                            or bool(target.stat().st_mode & 0o111) != bool(member.mode & 0o111)):
                                        raise ValueError(f"Refusing to overwrite existing artifact: {target}")
                                else:
                                    staged.chmod(member.mode & 0o777)
                                    staged.replace(target)
                            finally:
                                staged.unlink(missing_ok=True)
                        mode = "100755" if member.mode & 0o111 else "100644"
                        digest.update(fingerprint_record(mode, blob_hash.hexdigest(), name))
                        count += 1
            if digest.hexdigest() != info["digest"] or count != info["files"]:
                raise ValueError(f"Restored group fingerprint mismatch: {group}")
    log(f"Restored and verified artifacts from {commit}")


def restore_artifacts(repo, commit, destination):
    git = Git(Path(repo))
    index = git.load_json(commit, ARTIFACT_INDEX)
    if not index or index.get("layout") != LAYOUT or not index.get("complete"):
        raise ValueError("Only complete, recognized artifact snapshots can be restored")
    _restore_artifact_groups(git, commit, destination, index["groups"])


def restore_available_artifact_groups(repo, commit, destination, group_prefixes):
    """Restore verified groups from a partially published artifact snapshot.

    An interrupted publication may have a globally incomplete index while the
    groups already recorded in that index are durable and independently
    checksummed. This recovery entry point requires explicit group prefixes and
    restores only fully indexed groups beneath them. Normal fresh-clone startup
    continues to require a complete snapshot through :func:`restore_artifacts`.
    """

    git = Git(Path(repo))
    index = git.load_json(commit, ARTIFACT_INDEX)
    if not index or index.get("layout") != LAYOUT:
        raise ValueError("Unrecognized artifact snapshot")
    prefixes = tuple(safe_path(str(prefix).rstrip("/")) for prefix in group_prefixes)
    if not prefixes:
        raise ValueError("At least one artifact group prefix is required")
    groups = {
        group: info
        for group, info in index.get("groups", {}).items()
        if any(group == prefix or group.startswith(prefix + "/") for prefix in prefixes)
    }
    if not groups:
        raise ValueError("No indexed artifact groups match the requested prefixes")
    _restore_artifact_groups(
        git,
        commit,
        destination,
        groups,
        lfs_include=prefixes,
    )


def _materialize_primary_prefix(repo: Path, git: Git, primary_prefix: str) -> None:
    """Move a fresh flat primary projection under its internal worktree prefix."""

    if not primary_prefix:
        return
    destination = repo / primary_prefix
    raw_names = git.run("ls-tree", "-z", "--name-only", "HEAD").split(b"\0")
    names = [safe_path(raw.decode()) for raw in raw_names if raw]
    projected = [name for name in names if name != PRIMARY_INDEX]
    if destination.exists():
        if any((repo / name).exists() for name in projected):
            raise ValueError("Flat primary paths and internal prefix both exist")
        return
    destination.mkdir(parents=True)
    for name in projected:
        source = repo / name
        if not source.is_dir():
            raise ValueError(f"Unexpected flat publication root entry: {name!r}")
        source.replace(destination / name)


def prepare_source(repo, primary_branch, artifacts_branch, primary_prefix=""):
    """Validate split lineage; restore auxiliary files only on a fresh clone."""
    repo = Path(repo).resolve()
    git = Git(repo)
    primary_prefix = normalize_primary_prefix(primary_prefix)
    tip = git.remote_tip(primary_branch, required_paths=(PRIMARY_INDEX,))
    metadata = git.load_json(tip, PRIMARY_INDEX)
    head_result = subprocess.run(
        git.command("rev-parse", "--verify", "HEAD"),
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
    )
    head = head_result.stdout.decode().strip() if head_result.returncode == 0 else None
    if head is None:
        log("Source repository has an unborn HEAD; retaining the interrupted migration worktree")
        return
    if not metadata and head == tip:
        log("Primary branch has not been published yet; retaining its source checkout")
        return
    if not metadata or metadata.get("layout") != primary_layout(primary_prefix):
        raise ValueError("Unrecognized split publication metadata")
    stored_prefix = normalize_primary_prefix(metadata.get("source_prefix"))
    # The one-time main-branch migration predates explicit source-prefix
    # metadata. Existing continuation checkouts may adopt that projection, but
    # an explicitly different prefix is never accepted.
    if stored_prefix and stored_prefix != primary_prefix:
        raise ValueError("Publication source-prefix identity mismatch")
    if (metadata.get("primary_branch") != primary_branch
            or metadata.get("artifacts_branch") != artifacts_branch):
        raise ValueError("Publication branch identity mismatch")
    if head != tip:
        source = metadata["source_snapshot"]
        result = subprocess.run(git.command("merge-base", "--is-ancestor", source, head),
                                stderr=subprocess.DEVNULL)
        if result.returncode != 0:
            raise ValueError("Remote split snapshot is not from this local continuation; refusing to merge")
        log("Retaining full local ingestion worktree; publication has separate lineage")
        return
    if not metadata.get("artifacts_complete"):
        raise ValueError("Fresh clone has an incomplete auxiliary backup; do not start ingestion")
    _materialize_primary_prefix(repo, git, primary_prefix)
    commit = metadata["artifacts_commit"]
    marker = subprocess.run(git.command("config", "--get", "ingestion.restoredArtifacts"),
                            stdout=subprocess.PIPE)
    if marker.stdout.decode().strip() == commit:
        return
    git.remote_tip(
        artifacts_branch,
        required_paths=(ARTIFACT_INDEX,),
    )  # Imports archive trees and publication metadata if not already local.
    index = git.load_json(commit, ARTIFACT_INDEX)
    if not index or index.get("source_snapshot") != metadata["source_snapshot"]:
        raise ValueError("Primary and auxiliary snapshot identities differ")
    restore_artifacts(repo, commit, repo)
    from src.methods.tag_graph.ingestion.artifact_retention import (
        hydrate_resume_bundles,
    )

    hydrate_resume_bundles(repo)
    git.run("config", "ingestion.restoredArtifacts", commit)


def rebuild_source_snapshot(repo, primary_branch, primary_prefix=""):
    """Create a compact source root from the durable primary publication.

    This intentionally reads the remote Git tree instead of enumerating a
    legacy worktree containing millions of ignored cache files. The resulting
    source commit has one root and tracks only primary case outputs plus the
    local managed ignore policy.
    """

    repo = Path(repo).resolve()
    git = Git(repo)
    primary_prefix = normalize_primary_prefix(primary_prefix)
    tip = git.remote_tip(primary_branch, required_paths=(PRIMARY_INDEX,))
    metadata = git.load_json(tip, PRIMARY_INDEX)
    if not tip or not primary_metadata_matches(metadata, primary_prefix):
        raise ValueError("Cannot rebuild source from an unrecognized primary publication")

    entries = []
    for mode, kind, oid, name in root_tree_records(git, tip):
        if name in {PRIMARY_INDEX, ".gitattributes"}:
            continue
        if mode != "040000" or kind != "tree":
            raise ValueError(f"Unexpected primary publication root entry: {name!r}")
        entries.append((mode, kind, oid, name))
    if not entries or int(metadata.get("primary_files", 0)) <= 0:
        raise ValueError("Primary publication contains no ingestion outputs")

    corpus_tree = write_missing_tree(git, entries)
    root_entries = []
    if primary_prefix:
        parts = PurePosixPath(primary_prefix).parts
        nested_tree = corpus_tree
        for part in reversed(parts[1:]):
            nested_tree = write_missing_tree(
                git, [("040000", "tree", nested_tree, part)]
            )
        root_entries.append(("040000", "tree", nested_tree, parts[0]))
    else:
        root_entries.extend(entries)
    ignore = repo / ".gitignore"
    if ignore.is_file():
        root_entries.append(
            ("100644", "blob", git.blob(ignore.read_bytes()), ".gitignore")
        )
    tree = write_missing_tree(git, root_entries)
    commit = git.text(
        "commit-tree",
        tree,
        data=b"Rebuild compact ingestion source snapshot\n",
    )
    git.run("update-ref", "HEAD", commit)
    git.run("read-tree", commit)
    log(
        f"Rebuilt compact source root {commit[:12]} from "
        f"{metadata['primary_files']} durable primary files"
    )
    return commit


def adopt_rebuilt_source_snapshot(
    repo,
    primary_branch,
    artifacts_branch,
    primary_prefix="",
    use_lfs=False,
):
    """Point durable primary metadata at a rebuilt source without reindexing."""

    repo = Path(repo).resolve()
    git = Git(repo)
    primary_prefix = normalize_primary_prefix(primary_prefix)
    source = git.text("rev-parse", "HEAD")
    parent = git.remote_tip(primary_branch, required_paths=(PRIMARY_INDEX,))
    metadata = git.load_json(parent, PRIMARY_INDEX)
    if not parent or not primary_metadata_matches(metadata, primary_prefix):
        raise ValueError("Cannot adopt source for an unrecognized primary publication")
    if metadata.get("primary_branch") != primary_branch:
        raise ValueError("Primary publication branch identity mismatch")
    if metadata.get("artifacts_branch") != artifacts_branch:
        raise ValueError("Artifacts publication branch identity mismatch")

    updated = dict(metadata)
    updated.update(
        source_snapshot=source,
        artifacts_complete=False,
        archive_storage="lfs" if use_lfs else "git",
    )
    metadata_oid = git.blob(
        (json.dumps(updated, sort_keys=True, indent=2) + "\n").encode()
    )
    entries = [
        entry for entry in root_tree_records(git, parent) if entry[3] != PRIMARY_INDEX
    ]
    entries.append(("100644", "blob", metadata_oid, PRIMARY_INDEX))
    tree = write_missing_tree(git, entries)
    published = git.publish(
        primary_branch,
        tree,
        parent,
        f"Adopt compact ingestion source snapshot {source}",
    )
    updated["publication_commit"] = published
    log(f"Adopted compact source root {source[:12]} without reindexing primary files")
    return updated


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--primary-branch", default=os.environ.get("DATA_REPO_BRANCH", "four-pass-v6"))
    parser.add_argument("--artifacts-branch")
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--rebuild-source", action="store_true")
    parser.add_argument("--adopt-rebuilt-source", action="store_true")
    parser.add_argument("--git-lfs", action="store_true")
    parser.add_argument("--allow-empty", action="store_true")
    parser.add_argument("--changed-paths-file", type=Path)
    parser.add_argument("--defer-artifacts", action="store_true")
    parser.add_argument(
        "--primary-prefix",
        default=os.environ.get("DATA_REPO_PRIMARY_PREFIX", ""),
    )
    parser.add_argument("--restore-commit")
    parser.add_argument("--destination", type=Path)
    args = parser.parse_args()
    args.artifacts_branch = args.artifacts_branch or os.environ.get("DATA_REPO_ARTIFACTS_BRANCH", args.primary_branch + "-artifacts")
    if args.restore_commit:
        if args.destination is None:
            parser.error("--restore-commit requires --destination")
        restore_artifacts(args.repo, args.restore_commit, args.destination)
    elif args.adopt_rebuilt_source:
        adopt_rebuilt_source_snapshot(
            args.repo,
            args.primary_branch,
            args.artifacts_branch,
            primary_prefix=args.primary_prefix,
            use_lfs=args.git_lfs,
        )
    elif args.rebuild_source:
        rebuild_source_snapshot(
            args.repo,
            args.primary_branch,
            primary_prefix=args.primary_prefix,
        )
    elif args.prepare:
        prepare_source(
            args.repo,
            args.primary_branch,
            args.artifacts_branch,
            primary_prefix=args.primary_prefix,
        )
    else:
        publish_snapshot(
            args.repo,
            args.primary_branch,
            args.artifacts_branch,
            use_lfs=args.git_lfs,
            allow_empty=args.allow_empty,
            changed_paths_file=args.changed_paths_file,
            primary_prefix=args.primary_prefix,
            defer_artifacts=args.defer_artifacts,
        )


if __name__ == "__main__":
    main()
