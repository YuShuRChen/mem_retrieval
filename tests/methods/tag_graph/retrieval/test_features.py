from dataclasses import dataclass

from src.methods.tag_graph.retrieval.features import build_session_features


@dataclass(frozen=True)
class Note:
    text: str


@dataclass(frozen=True)
class Unit:
    unit_id: str
    notes: tuple[Note, ...]


def test_build_session_features_separates_tags_and_body_tokens() -> None:
    units = (
        Unit(
            "session-1",
            (
                Note(
                    "#what:health/neck_pain #who:person/alex\n"
                    "Alex described a whiplash injury."
                ),
            ),
        ),
    )

    (features,) = build_session_features(units)

    assert features.session_id == "session-1"
    assert features.note_count == 1
    assert features.tag_paths == frozenset({"health/neck_pain", "person/alex"})
    assert features.faceted_tag_paths == frozenset(
        {"what:health/neck_pain", "who:person/alex"}
    )
    assert "neck" in features.tag_tokens
    assert "whiplash" in features.lexical_tokens
    assert "neck" not in features.lexical_tokens


def test_build_session_features_can_skip_body_indexing() -> None:
    units = (Unit("session-1", (Note("#what:travel/paris\nVisited France."),)),)

    (features,) = build_session_features(units, include_body=False)

    assert features.lexical_tokens == frozenset()
    assert features.faceted_tag_paths == frozenset({"what:travel/paris"})
