from src.methods.tag_graph.retrieval.filtering import (
    SessionFeatures,
    SessionFilter,
    filter_tokens,
)


def test_session_filter_returns_unordered_candidates_from_distinct_evidence() -> None:
    sessions = SessionFilter((
        SessionFeatures("text", filter_tokens("Maya adopted a dog"), frozenset(), 2),
        SessionFeatures("tag", frozenset(), filter_tokens("pet adoption Maya"), 1),
        SessionFeatures("other", filter_tokens("weather forecast"), frozenset(), 1),
    ))

    assert sessions.filter("Did Maya adopt a pet?", mode="lexical") == {"text"}
    assert sessions.filter("Did Maya adopt a pet?", mode="tags") == {"tag"}
    assert sessions.filter("Did Maya adopt a pet?", mode="union") == {"text", "tag"}
    assert sessions.filter("Did Maya adopt a pet?", mode="union", min_overlap=2) == {"tag"}
    assert sessions.filter("the and", mode="union") == {"text", "tag", "other"}


def test_filter_rejects_duplicate_sessions_and_invalid_settings() -> None:
    session = SessionFeatures("same", frozenset(), frozenset(), 1)
    try:
        SessionFilter((session, session))
    except ValueError as exc:
        assert "unique" in str(exc)
    else:
        raise AssertionError("duplicate session IDs must fail")

    session_filter = SessionFilter((session,))
    for kwargs in ({"mode": "bad"}, {"mode": "union", "min_overlap": 0}):
        try:
            session_filter.filter("query", **kwargs)
        except ValueError:
            pass
        else:
            raise AssertionError(f"invalid filter settings accepted: {kwargs}")


def test_shared_inflections_recover_tag_matches_without_changing_exact_baseline() -> None:
    sessions = (
        SessionFeatures("museum", frozenset(), filter_tokens("location/metropolitan_museum"), 1),
        SessionFeatures("music", frozenset(), filter_tokens("activity/listening_music"), 1),
        SessionFeatures("cow", frozenset(), filter_tokens("goal/acquire_cow"), 1),
        SessionFeatures("unrelated", frozenset(), filter_tokens("family/sisters_brother"), 1),
    )
    normalized = SessionFilter(sessions)
    exact = SessionFilter(sessions, normalization="exact")

    assert normalized.filter("Which museums?", mode="tags") == {"museum"}
    assert normalized.filter("What did I listen to?", mode="tags") == {"music"}
    assert normalized.filter("How many cows?", mode="tags") == {"cow"}
    assert normalized.filter("siblings", mode="tags") == set()
    assert exact.filter("Which museums?", mode="tags") == set()
    assert exact.filter("What did I listen to?", mode="tags") == set()
    assert normalized.filter("Which museums?", mode="tags", min_overlap=2) == set()
    assert normalized.filter("evening activities", mode="tags") == set()


def test_parent_expansion_adds_siblings_without_falling_back_to_generic_root() -> None:
    paths = {
        "seed": "activity/travel/new_york/museum",
        "sibling": "activity/travel/new_york/gallery",
        "cousin": "activity/travel/boston/park",
        "unrelated": "activity/dining/boston/restaurant",
    }
    sessions = SessionFilter(
        SessionFeatures(
            session_id, frozenset(), filter_tokens(path), 1,
            frozenset({path}),
        )
        for session_id, path in paths.items()
    )
    assert sessions.filter("museums", mode="tags") == {"seed"}
    assert sessions.filter("museums", mode="tags", parent_hops=1) == {
        "seed", "sibling",
    }
    assert sessions.filter("museums", mode="tags", parent_hops=2) == {
        "seed", "sibling", "cousin",
    }


def test_parent_expansion_does_not_seed_from_unmatched_tags_in_body_hits() -> None:
    sessions = SessionFilter((
        SessionFeatures(
            "body", filter_tokens("museum"), filter_tokens("activity/travel/new_york/gallery"),
            1, frozenset({"activity/travel/new_york/gallery"}),
        ),
        SessionFeatures(
            "related", frozenset(), filter_tokens("activity/travel/new_york/park"),
            1, frozenset({"activity/travel/new_york/park"}),
        ),
    ))
    assert sessions.filter("museum", mode="union", parent_hops=2) == {"body"}
