from datetime import date
from src.ingestion.contracts import IngestionCaseInput, IngestionTurnInput
from src.methods.tag_graph.ingestion.resume import (
    build_resumable_work_plan,
)


def _interaction(interaction_id, ordinal):
    return IngestionTurnInput(
        turn_id=interaction_id,
        source_id=interaction_id,
        session_id="session-1",
        messages=(),
        occurred_on=date(2026, 8, 1),
        ordinal=ordinal,
    )


def test_resumable_work_plan_preloads_turns_with_stored_notes(tmp_path):
    case = IngestionCaseInput(
        source="test",
        case_id="case-1",
        artifact_name="case-1",
        turns=(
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
        output_root=tmp_path,
    )

    assert work_plan.completed_turns == frozenset(
        {
            ("case-1", "turn-1"),
            ("case-1", "turn-3"),
        }
    )
    assert work_plan.total_turns == 3


def test_resumable_work_plan_ignores_unrecognized_markdown(tmp_path):
    case = IngestionCaseInput(
        source="test",
        case_id="case-1",
        artifact_name="case-1",
        turns=(_interaction("turn-1", 1),),
    )
    case_dir = tmp_path / case.case_id
    case_dir.mkdir()
    (case_dir / "README.md").write_text("not a note", encoding="utf-8")

    work_plan = build_resumable_work_plan(
        (case,),
        output_root=tmp_path,
    )

    assert work_plan.completed_turns == frozenset()
