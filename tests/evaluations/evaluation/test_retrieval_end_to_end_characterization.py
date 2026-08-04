from datetime import date
from pathlib import Path

import pytest

import src.methods.tag_graph.retrieval as retrieval_module
from src.evaluations.evaluation.retrievers.adaptive_graph import AdaptiveGraphRetriever
from src.evaluations.evaluation.retrievers.taggraph import TagGraphRetriever


CASE_DIR = Path(__file__).resolve().parents[2] / "fixtures" / "retrieval_case"
QUERY = "attended lgbtq support group"


class FixedDate(date):
    @classmethod
    def today(cls):
        return cls(2025, 1, 1)


EXPECTED = {
    "baseline": [
        ("2024-01-04-004-direct.md", 1.5350332530),
        ("2024-01-03-003-sibling.md", 1.3447720048),
        ("2024-01-02-002-ancestor.md", 1.1960864152),
        ("2024-01-01-001-unrelated.md", 0.1257437814),
    ],
    "no_recency": [
        ("2024-01-04-004-direct.md", 2.4402642946),
        ("2024-01-03-003-sibling.md", 2.1381725787),
        ("2024-01-02-002-ancestor.md", 1.9020917159),
        ("2024-01-01-001-unrelated.md", 0.2),
    ],
    "no_siblings": [
        ("2024-01-04-004-direct.md", 1.2834157120),
        ("2024-01-02-002-ancestor.md", 1.1960864152),
        ("2024-01-03-003-sibling.md", 1.0931979236),
    ],
    "token_idf_match": [
        ("2024-01-04-004-direct.md", 1.1461379013),
        ("2024-01-02-002-ancestor.md", 0.3511653678),
        ("2024-01-03-003-sibling.md", 0.3110248601),
    ],
    "complete_tag_idf": [
        ("2024-01-04-004-direct.md", 1.8849320937),
        ("2024-01-02-002-ancestor.md", 0.4988732427),
        ("2024-01-03-003-sibling.md", 0.4587581774),
    ],
    "max_per_branch": [
        ("2024-01-04-004-direct.md", 1.8849320937),
        ("2024-01-02-002-ancestor.md", 0.4988732427),
        ("2024-01-03-003-sibling.md", 0.4587581774),
        ("2024-01-01-001-unrelated.md", 0.0),
    ],
    "full_specificity": [
        ("2024-01-04-004-direct.md", 1.5402642946),
        ("2024-01-02-002-ancestor.md", 0.5020917159),
        ("2024-01-03-003-sibling.md", 0.2381725787),
        ("2024-01-01-001-unrelated.md", 0.0),
    ],
}


@pytest.fixture(autouse=True)
def fixed_retrieval_date(monkeypatch):
    monkeypatch.setattr(retrieval_module, "date", FixedDate)


@pytest.mark.parametrize("mode", list(EXPECTED))
def test_tag_graph_adapter_all_modes_end_to_end(mode):
    retriever = TagGraphRetriever(
        case_dir=CASE_DIR,
        method_options={"use_tfidf": True, "mode": mode},
    )
    results = retriever.search(QUERY, depth=10)

    assert [(item.filename, round(item.score, 10)) for item in results] == EXPECTED[mode]
    assert all(item.path is not None and item.path.name == item.filename for item in results)


def test_tag_graph_adapter_diagnostics_end_to_end():
    retriever = TagGraphRetriever(
        case_dir=CASE_DIR,
        method_options={
            "use_tfidf": True,
            "mode": "complete_tag_idf",
            "debug_diagnostics": True,
        },
    )
    results = retriever.search(QUERY, depth=4)
    diagnostics = results[0].metadata["diagnostics"]

    assert results[0].filename == "2024-01-04-004-direct.md"
    assert diagnostics["direct_tag_contribution"] == pytest.approx(2.4562391863)
    assert diagnostics["lexical_content_score"] == pytest.approx(0.5402642946)
    assert diagnostics["recency_multiplier"] == pytest.approx(0.6290438525)
    assert sorted(diagnostics["branches_used"]) == ["event"]


def test_adaptive_graph_adapter_end_to_end():
    retriever = AdaptiveGraphRetriever(case_dir=CASE_DIR)
    results = retriever.search(QUERY, depth=4)

    assert [(item.filename, round(item.score, 12)) for item in results] == [
        ("2024-01-04-004-direct.md", 0.038922306870),
        ("2024-01-03-003-sibling.md", 0.023187426718),
        ("2024-01-02-002-ancestor.md", 0.018087553115),
        ("2024-01-01-001-unrelated.md", 0.003132632104),
    ]
    assert all(item.metadata == {} for item in results)
