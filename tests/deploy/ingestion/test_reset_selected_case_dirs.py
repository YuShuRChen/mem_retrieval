import json

import pytest

from deploy.ingestion.reset_selected_case_dirs import archive_selected_cases


def test_archives_complete_case_directories_once(tmp_path):
    base_dir = tmp_path / "gemma"
    base_dir.mkdir()
    case_dir = base_dir / "case_one"
    case_dir.mkdir()
    (case_dir / "ontology.md").write_text("# Ontology\n", encoding="utf-8")
    marker = tmp_path / "reset-marker.json"

    result = archive_selected_cases(
        base_dir=base_dir,
        case_ids=("case_one", "case_two"),
        marker=marker,
        reason="test replay",
    )

    destination = (
        base_dir
        / "_diagnostics"
        / "full_case_resets"
        / "case_one"
        / "reset-0001"
    )
    assert result["status"] == "complete"
    assert not case_dir.exists()
    assert (destination / "ontology.md").read_text(encoding="utf-8") == "# Ontology\n"
    assert json.loads(
        (destination / "full_case_reset.json").read_text(encoding="utf-8")
    )["reason"] == "test replay"
    assert marker.is_file()

    repeated = archive_selected_cases(
        base_dir=base_dir,
        case_ids=("case_one", "case_two"),
        marker=marker,
        reason="test replay",
    )
    assert repeated["status"] == "already_complete"
    assert not (destination.parent / "reset-0002").exists()


def test_rejects_unsafe_case_id_before_moving_anything(tmp_path):
    base_dir = tmp_path / "gemma"
    base_dir.mkdir()
    case_dir = base_dir / "case_one"
    case_dir.mkdir()

    with pytest.raises(ValueError, match="Unsafe case IDs"):
        archive_selected_cases(
            base_dir=base_dir,
            case_ids=("case_one", "../other"),
            marker=tmp_path / "marker.json",
            reason="test replay",
        )

    assert case_dir.is_dir()
