from __future__ import annotations

import json
from pathlib import Path
import tarfile

from src.methods.tag_graph.ingestion.artifact_retention import (
    COLD_ARCHIVE,
    COLD_DIRECTORY,
    COMPLETION_MARKER,
    RESUME_ARCHIVE,
    RESUME_DIRECTORY,
    bundle_existing_state,
    bundle_resume_state,
    compact_completed_case,
    hydrate_resume_bundles,
    install_managed_gitignore,
)


def _case(tmp_path: Path) -> Path:
    case = tmp_path / "benchmark/tag_graph/openai/model/case"
    (case / ".ingestion_audit").mkdir(parents=True)
    (case / ".ingestion_audit/turn.json").write_text('{"audit":true}\n')
    (case / ("a" * 40 + ".json")).write_text('{"text":"cached"}\n')
    (case / "ingestion.log").write_text("provider failure\ncompleted\n")
    (case / "_diagnostics").mkdir()
    (case / "_diagnostics/retry.json").write_text('{"retry":true}\n')
    (case / "bad.json.failed-1.txt").write_text("bad response\n")
    (case / "ingestion_manifest.json").write_text('{"pipeline_version":"v6"}\n')
    return case


def _names(path: Path) -> set[str]:
    with tarfile.open(path, mode="r:gz") as archive:
        return set(archive.getnames())


def test_incomplete_resume_bundle_keeps_functional_state_only(tmp_path: Path) -> None:
    case = _case(tmp_path)

    bundle = bundle_resume_state(case, completed=False)

    assert _names(bundle) == {
        ".ingestion_audit/turn.json",
        "a" * 40 + ".json",
    }
    assert "ingestion.log" not in _names(bundle)
    assert not any(name.startswith("_diagnostics/") for name in _names(bundle))


def test_completed_case_cold_packs_cache_and_log_and_prunes_retry_debris(
    tmp_path: Path,
) -> None:
    case = _case(tmp_path)

    payload = compact_completed_case(
        case,
        case_id="case",
        summary={"processed_count": 2},
    )

    cold = case / COLD_DIRECTORY / COLD_ARCHIVE
    resume = case / RESUME_DIRECTORY / RESUME_ARCHIVE
    assert _names(cold) == {"a" * 40 + ".json", "ingestion.log"}
    assert _names(resume) == {
        ".ingestion_audit/turn.json",
        COMPLETION_MARKER,
    }
    assert payload["prompt_cache_files"] == 1
    assert not (case / ("a" * 40 + ".json")).exists()
    assert not (case / "ingestion.log").exists()
    assert not (case / "_diagnostics").exists()
    assert not (case / "bad.json.failed-1.txt").exists()

    original = cold.read_bytes()
    (case / "ingestion.log").write_text("replay skipped\n")
    compact_completed_case(case, case_id="case")
    assert cold.read_bytes() == original
    assert not (case / "ingestion.log").exists()


def test_hydrate_restores_resume_state_but_not_cold_archive(tmp_path: Path) -> None:
    case = _case(tmp_path)
    compact_completed_case(case, case_id="case")
    audit = case / ".ingestion_audit/turn.json"
    audit.unlink()

    restored = hydrate_resume_bundles(tmp_path)

    assert restored == 2
    assert json.loads(audit.read_text()) == {"audit": True}
    assert not (case / ("a" * 40 + ".json")).exists()
    assert not (case / "ingestion.log").exists()


def test_existing_state_migration_is_conservative_and_installs_ignores(
    tmp_path: Path,
) -> None:
    case = _case(tmp_path)

    assert bundle_existing_state(tmp_path) == 1

    assert _names(case / RESUME_DIRECTORY / RESUME_ARCHIVE) == {
        ".ingestion_audit/turn.json",
        "a" * 40 + ".json",
    }
    ignore = (tmp_path / ".gitignore").read_text()
    assert "**/.ingestion_audit/" in ignore
    assert "**/_diagnostics/" in ignore
    assert "**/????????????????????????????????????????.json" in ignore


def test_ignore_policy_can_be_installed_without_scanning_cases(tmp_path: Path) -> None:
    case = _case(tmp_path)

    target = install_managed_gitignore(tmp_path)

    assert target == tmp_path / ".gitignore"
    assert (case / ("a" * 40 + ".json")).is_file()
    assert not (case / RESUME_DIRECTORY / RESUME_ARCHIVE).exists()
    assert "**/.ingestion_audit/" in target.read_text()
