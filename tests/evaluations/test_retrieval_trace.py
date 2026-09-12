from pathlib import Path
from types import SimpleNamespace

import pytest

from src.evaluations.evaluation.retrieval_trace import (
    _resolve_note_identity_version,
)


def test_note_identity_override_must_match_the_corpus_manifest(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    manifest_path = tmp_path / "ingestion_manifest.json"
    manifest_path.touch()

    from src.ingestion import manifest as manifest_module

    monkeypatch.setattr(
        manifest_module,
        "read_ingestion_manifest",
        lambda _path: SimpleNamespace(
            source_identity={"note_identity_version": "compact_v0"}
        ),
    )

    assert _resolve_note_identity_version(tmp_path, None) == "compact_v0"
    with pytest.raises(ValueError, match="conflicts with the corpus manifest"):
        _resolve_note_identity_version(tmp_path, "legacy_v1")
