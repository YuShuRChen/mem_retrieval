import math

import pytest

from src.methods.retrieval.bm25 import BM25Retriever
from src.methods.retrieval.contracts import RetrievalDocument
from src.methods.retrieval.factory import create_document_retriever
from src.methods.retrieval.tfidf import TfidfRetriever


DOCUMENTS = (
    RetrievalDocument(document_id="b", text="coffee coffee creamer target"),
    RetrievalDocument(document_id="a", text="coffee shop"),
    RetrievalDocument(document_id="c", text="unrelated hiking trip"),
)


def test_bm25_returns_actual_scores_and_stable_ties():
    retriever = BM25Retriever(DOCUMENTS)

    hits = retriever.search("coffee creamer", depth=3)

    assert [hit.document_id for hit in hits] == ["b", "a", "c"]
    assert hits[0].score > hits[1].score > hits[2].score
    assert hits[2].score == 0.0


def test_bm25_preserves_query_term_frequency():
    retriever = BM25Retriever(DOCUMENTS)

    once = retriever.score_all("creamer")["b"]
    twice = retriever.score_all("creamer creamer")["b"]

    assert twice == pytest.approx(2 * once)


def test_tfidf_returns_cosine_scores_and_stable_zero_score_ties():
    documents = DOCUMENTS + (
        RetrievalDocument(document_id="d", text="another unrelated walk"),
    )
    retriever = TfidfRetriever(documents)

    hits = retriever.search("coffee creamer", depth=4)

    assert [hit.document_id for hit in hits[:2]] == ["b", "a"]
    assert 0 < hits[0].score <= 1
    assert hits[0].score > hits[1].score
    assert [(hit.document_id, hit.score) for hit in hits[2:]] == [
        ("c", 0.0),
        ("d", 0.0),
    ]


def test_tfidf_idf_counts_documents_not_total_term_occurrences():
    retriever = TfidfRetriever(DOCUMENTS)

    assert retriever._idf["coffee"] == pytest.approx(
        math.log((1 + len(DOCUMENTS)) / (1 + 2)) + 1.0
    )


def test_factory_validates_method_specific_options():
    retriever = create_document_retriever(
        method="bm25",
        documents=DOCUMENTS,
        method_options={"k1": 1.2, "b": 0.5},
    )
    assert isinstance(retriever, BM25Retriever)

    with pytest.raises(ValueError, match="Unsupported TF-IDF"):
        create_document_retriever(
            method="tfidf", documents=DOCUMENTS, method_options={"b": 0.5}
        )


def test_duplicate_document_ids_are_rejected():
    duplicates = (
        RetrievalDocument(document_id="same", text="one"),
        RetrievalDocument(document_id="same", text="two"),
    )
    with pytest.raises(ValueError, match="unique"):
        BM25Retriever(duplicates)
    with pytest.raises(ValueError, match="unique"):
        TfidfRetriever(duplicates)
