from __future__ import annotations

import json
from pathlib import Path

import pytest

from deploy.nautilus.ingestion.dirty_paths import DirtyPathJournal


def test_dirty_path_marker_is_generation_safe(tmp_path: Path) -> None:
    journal = DirtyPathJournal(tmp_path / "dirty")
    path = "run/benchmark/tag_graph/openai/model/case-1"
    journal.mark(path, active=True)
    first = journal.snapshot()

    journal.mark(path, active=False)
    assert journal.clear_published(first) == 0
    second = journal.snapshot()
    assert len(second) == 1
    assert second[0]["active"] is False

    assert journal.clear_published(second) == 1
    assert journal.snapshot() == []


def test_incremental_state_is_initialized_explicitly(tmp_path: Path) -> None:
    journal = DirtyPathJournal(tmp_path / "dirty")

    assert not journal.is_initialized()
    journal.initialize()
    assert journal.is_initialized()

    marker = tmp_path / "dirty" / ".incremental-checkpoints-v1"
    marker.write_text('{"schema_version":999}\n')
    with pytest.raises(ValueError, match="Invalid incremental-checkpoint"):
        journal.is_initialized()


def test_active_marker_is_never_cleared_by_checkpoint(tmp_path: Path) -> None:
    journal = DirtyPathJournal(tmp_path / "dirty")
    journal.mark("run/tag_graph/openai/model/case-1", active=True)
    snapshot = journal.snapshot()

    assert journal.clear_published(snapshot) == 0
    assert journal.snapshot() == snapshot


@pytest.mark.parametrize(
    "path", ("", "../case", "/absolute", "run/.git/index", "bad\npath")
)
def test_dirty_journal_rejects_unsafe_paths(tmp_path: Path, path: str) -> None:
    with pytest.raises(ValueError, match="Unsafe"):
        DirtyPathJournal(tmp_path / "dirty").mark(path, active=False)


def test_marker_tampering_fails_closed(tmp_path: Path) -> None:
    journal = DirtyPathJournal(tmp_path / "dirty")
    journal.mark("run/tag_graph/openai/model/case-1", active=False)
    marker = next((tmp_path / "dirty").glob("*.json"))
    payload = json.loads(marker.read_text())
    payload["path"] = "other/tag_graph/openai/model/case-2"
    marker.write_text(json.dumps(payload))

    with pytest.raises(ValueError, match="name mismatch"):
        journal.snapshot()
