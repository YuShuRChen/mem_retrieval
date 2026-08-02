from src.methods.tag_graph.ingestion.evidence import match_evidence
from src.methods.tag_graph.ingestion.extraction_contracts import EvidenceStatus


def test_designated_source_wins_even_when_evidence_appears_elsewhere():
    result = match_evidence(
        "I bought a car",
        current_source="Today I bought a car.",
        previous_context="Yesterday I bought a car.",
        wrong_speaker_source="You said I bought a car.",
    )

    assert result.status is EvidenceStatus.CURRENT_SOURCE
    assert result.canonical_evidence == "I bought a car"
    assert result.spans[0].text == "I bought a car"


def test_leaks_and_missing_evidence_have_distinct_statuses():
    previous = match_evidence(
        "I own a dog",
        current_source="I bought a car",
        previous_context="I own a dog",
    )
    wrong_speaker = match_evidence(
        "Use pathlib",
        current_source="I recommend SQLite",
        wrong_speaker_source="Use pathlib",
    )
    missing = match_evidence(
        "I own a boat",
        current_source="I bought a car",
    )

    assert previous.status is EvidenceStatus.PREVIOUS_CONTEXT
    assert wrong_speaker.status is EvidenceStatus.WRONG_SPEAKER
    assert missing.status is EvidenceStatus.NOT_FOUND


def test_normalization_returns_original_source_span():
    result = match_evidence(
        "i   bought a new car today",
        current_source="She said: \u201cI bought a new car today.\u201d",
    )

    assert result.status is EvidenceStatus.CURRENT_SOURCE
    assert result.canonical_evidence == "I bought a new car today"
    assert "whitespace" in result.normalizations


def test_markdown_link_uses_visible_text_not_url():
    result = match_evidence(
        "Read Atomic Habits",
        current_source="Read [Atomic Habits](https://example.test/book) next.",
    )

    assert result.status is EvidenceStatus.CURRENT_SOURCE
    assert result.canonical_evidence == "Read [Atomic Habits"


def test_ellipsis_requires_meaningful_ordered_segments():
    source = "I bought a new car because my old one broke down yesterday."

    valid = match_evidence(
        "I bought a new car ... my old one broke down",
        current_source=source,
    )
    reversed_result = match_evidence(
        "my old one broke down ... I bought a new car",
        current_source=source,
    )
    fragments = match_evidence(
        "bought ... car ... yesterday",
        current_source=source,
    )

    assert valid.status is EvidenceStatus.CURRENT_SOURCE
    assert len(valid.spans) == 2
    assert reversed_result.status is EvidenceStatus.NOT_FOUND
    assert fragments.status is EvidenceStatus.MALFORMED


def test_empty_and_non_string_evidence_are_malformed():
    assert match_evidence("", current_source="x").status is EvidenceStatus.MALFORMED
    assert match_evidence(None, current_source="x").status is EvidenceStatus.MALFORMED
