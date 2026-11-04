from src.evaluations.tag_graph.retrieval.experiments.exact_evidence_packing import (
    _answer_end,
    _audit_budget,
)


class CharacterEncoding:
    def encode(self, text: str, **_: object) -> list[str]:
        return list(text)


def test_answer_end_requires_every_marked_span() -> None:
    encoding = CharacterEncoding()

    end, missing = _answer_end(encoding, "prefix first middle second", ("first", "second"))
    incomplete, missing_incomplete = _answer_end(encoding, "prefix first", ("first", "second"))

    assert end == len("prefix first middle second")
    assert missing == ()
    assert incomplete is None
    assert missing_incomplete == ("second",)


def test_budget_audit_counts_span_only_when_visible() -> None:
    from src.evaluations.tag_graph.retrieval.experiments.exact_evidence_packing import EvidenceNote

    result = _audit_budget(
        ("first.md", "gold.md"),
        evidence={"gold.md": EvidenceNote("gold.md", ("answer",))},
        note_texts={"first.md": "12345", "gold.md": "answer-more"},
        token_counts={"first.md": 5, "gold.md": 11},
        answer_ends={"gold.md": 6},
        budget=10,
    )

    assert result["started_any_evidence_10"] is True
    assert result["full_note_any_evidence_10"] is False
    assert result["answer_span_any_evidence_10"] is False
    assert result["tokens_used_10"] == 10
