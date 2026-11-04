from datetime import date, datetime
from pathlib import Path
from unittest.mock import patch

from src.benchmarks.contracts import BenchmarkCase, BenchmarkInteraction
from src.evaluations.evaluation.protocols import RawRetrievedItem
from src.evaluations.evaluation.retrievers.taggraph_documents import (
    TagGraphDocumentRetriever,
)


def test_taggraph_document_adapter_preserves_exact_source_provenance(tmp_path):
    note = tmp_path / "2026-01-01-001-memory.md"
    note.write_text("#what:test\n\nUser: remembered evidence", encoding="utf-8")
    (tmp_path / "ontology.md").write_text("#what", encoding="utf-8")
    case = BenchmarkCase(
        benchmark="example",
        case_id="case-1",
        display_name="Example",
        interactions=(
            BenchmarkInteraction(
                interaction_id="interaction-1",
                source_id="source-1",
                session_id="session-1",
                user_text="remembered evidence",
                assistant_text="",
                occurred_at=datetime(2026, 1, 1),
                note_date=date(2026, 1, 1),
                note_ordinal=1,
            ),
        ),
    )

    with patch(
        "src.evaluations.evaluation.retrievers.taggraph_documents.TagGraphRetriever"
    ) as wrapped:
        wrapped.return_value.search.return_value = (
            RawRetrievedItem(filename=note.name, path=note, score=0.75),
        )
        retriever = TagGraphDocumentRetriever(
            case=case,
            case_dir=tmp_path,
            method_options={"use_tfidf": False},
        )
        hits = retriever.search("evidence", depth=5)

    document = retriever.documents[note.name]
    assert document.source_ids == ("source-1",)
    assert document.interaction_ids == ("interaction-1",)
    assert document.session_id == "session-1"
    assert document.metadata["memory_system"] == "tag_graph"
    assert [(hit.document_id, hit.score) for hit in hits] == [(note.name, 0.75)]
    wrapped.return_value.search.assert_called_once_with("evidence", depth=5)
    assert "ontology.md" not in retriever.documents


def test_taggraph_document_adapter_fixes_and_restores_evaluation_date(tmp_path):
    note = tmp_path / "2026-01-01-001-memory.md"
    note.write_text("#what:test\n\nUser: remembered evidence", encoding="utf-8")
    case = BenchmarkCase(
        benchmark="example",
        case_id="case-1",
        display_name="Example",
        interactions=(
            BenchmarkInteraction(
                interaction_id="interaction-1",
                source_id="source-1",
                session_id="session-1",
                user_text="remembered evidence",
                assistant_text="",
                occurred_at=datetime(2026, 1, 1),
                note_date=date(2026, 1, 1),
                note_ordinal=1,
            ),
        ),
    )
    observed_dates = []

    def observe_date(*_args, **_kwargs):
        import src.methods.tag_graph.retrieval as retrieval_package

        observed_dates.append(retrieval_package.date.today())
        return ()

    import src.methods.tag_graph.retrieval as retrieval_package

    original_date = retrieval_package.date
    with patch(
        "src.evaluations.evaluation.retrievers.taggraph_documents.TagGraphRetriever"
    ) as wrapped:
        wrapped.return_value.search.side_effect = observe_date
        retriever = TagGraphDocumentRetriever(
            case=case,
            case_dir=tmp_path,
            reference_date=date(2026, 1, 2),
        )
        retriever.search("evidence", depth=5)

    assert observed_dates == [date(2026, 1, 2)]
    assert retrieval_package.date is original_date
