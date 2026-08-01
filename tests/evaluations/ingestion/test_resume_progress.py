from datetime import date
from types import SimpleNamespace

from src.evaluations.ingestion.resume_progress import (
    build_resumable_work_plan,
)


def _interaction(interaction_id, ordinal):
    return SimpleNamespace(
        interaction_id=interaction_id,
        session_id="session-1",
        note_date=date(2026, 8, 1),
        note_ordinal=ordinal,
    )


def test_resumable_work_plan_preloads_turns_with_stored_notes(tmp_path):
    case = SimpleNamespace(
        case_id="case-1",
        interactions=(
            _interaction("turn-1", 1),
            _interaction("turn-2", 2),
            _interaction("turn-3", 3),
        ),
    )
    case_dir = tmp_path / case.case_id
    case_dir.mkdir()
    (case_dir / "2026-08-01-001-first-note.md").write_text(
        "first",
        encoding="utf-8",
    )
    (case_dir / "2026-08-01-003-third-note.md").write_text(
        "third",
        encoding="utf-8",
    )
    (case_dir / "ontology.md").write_text(
        "ontology",
        encoding="utf-8",
    )

    work_plan = build_resumable_work_plan(
        (case,),
        case_dir_for=lambda selected: tmp_path / selected.case_id,
    )

    assert work_plan.completed_turns == frozenset(
        {
            ("case-1", "turn-1"),
            ("case-1", "turn-3"),
        }
    )
    assert work_plan.total_turns == 3


def test_resumable_work_plan_ignores_unrecognized_markdown(tmp_path):
    case = SimpleNamespace(
        case_id="case-1",
        interactions=(_interaction("turn-1", 1),),
    )
    case_dir = tmp_path / case.case_id
    case_dir.mkdir()
    (case_dir / "README.md").write_text("not a note", encoding="utf-8")

    work_plan = build_resumable_work_plan(
        (case,),
        case_dir_for=lambda selected: tmp_path / selected.case_id,
    )

    assert work_plan.completed_turns == frozenset()
