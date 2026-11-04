from pathlib import Path

from src.benchmarks.adapter import BenchmarkAdapter
from src.benchmarks.contracts import (
    BenchmarkCase,
    BenchmarkQuery,
    RelevanceAnnotation,
    RetrievedNote,
)
from src.evaluations.retrieval.compare_methods import (
    document_is_relevant,
    evaluate_query,
    parse_args,
)
from src.methods.retrieval.contracts import RetrievalDocument


class IdentityAdapter(BenchmarkAdapter):
    name = "identity"

    def load_cases(self, dataset_path, *, split=None, limit=None):
        return ()

    def load_queries(self, dataset_path, *, split=None, limit=None):
        return ()

    def output_case_name(self, case: BenchmarkCase) -> str:
        return case.case_id

    def is_relevant(self, query: BenchmarkQuery, note: RetrievedNote) -> bool:
        return (
            note.source_id in query.relevance.evidence_ids
            or note.metadata.get("interaction_id") in query.relevance.evidence_ids
        )

    def gold_relevance_count(self, query):
        return len(query.relevance.evidence_ids)

    def result_metadata(self, query):
        return {}


QUERY = BenchmarkQuery(
    benchmark="identity",
    query_id="q1",
    case_id="case-1",
    question="Where was the coupon used?",
    gold_answer="Target",
    relevance=RelevanceAnnotation(evidence_ids=("evidence-2",)),
)


def test_grouped_session_is_relevant_when_any_turn_is_evidence():
    document = RetrievalDocument(
        document_id="session:s1",
        text="Several original turns",
        source_ids=("evidence-1", "evidence-2"),
        interaction_ids=("i1", "i2"),
        session_id="s1",
    )

    assert document_is_relevant(
        adapter=IdentityAdapter(), query=QUERY, document=document
    )


def test_query_metrics_use_selected_document_as_relevance_unit():
    documents = (
        RetrievalDocument(document_id="d1", text="no", source_ids=("other",)),
        RetrievalDocument(document_id="d2", text="yes", source_ids=("evidence-2",)),
    )

    row = evaluate_query(
        benchmark="identity",
        split=None,
        method="bm25",
        document_view="raw_turn",
        adapter=IdentityAdapter(),
        query=QUERY,
        documents=documents,
        ranked_document_ids=("d1", "d2"),
        cutoffs=(1, 2),
    )

    assert row.relevant_documents == 1
    assert row.first_relevant_rank == 2
    assert row.reciprocal_rank == 0.5
    assert row.hit_at == {1: 0.0, 2: 1.0}
    assert row.recall_at == {1: 0.0, 2: 1.0}


def test_cli_accepts_repeatable_methods_and_document_views():
    args = parse_args(
        [
            "--benchmark", "locomo",
            "--dataset", "locomo.json",
            "--method", "bm25",
            "--method", "tfidf",
            "--document-view", "raw_turn",
            "--document-view", "raw_session",
        ]
    )

    assert args.dataset == Path("locomo.json")
    assert args.method == ["bm25", "tfidf"]
    assert args.document_view == ["raw_turn", "raw_session"]


def test_cli_accepts_native_taggraph_condition():
    args = parse_args(
        [
            "--benchmark", "longmemeval",
            "--dataset", "oracle.json",
            "--method", "tag_graph",
            "--document-view", "native",
            "--corpus-root", "corpus",
        ]
    )

    assert args.method == ["tag_graph"]
    assert args.document_view == ["native"]
    assert args.corpus_root == Path("corpus")
