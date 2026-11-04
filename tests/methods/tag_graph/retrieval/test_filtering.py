from src.methods.tag_graph.retrieval.filtering import (
    SessionFeatures,
    SessionFilter,
    expand_candidates_by_facet,
    facet_candidate_ids,
    filter_tokens,
    fuse_candidate_channels,
    infer_query_facets,
    merge_candidate_expansion,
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


def test_candidate_fusion_retains_provenance_and_two_tier_order() -> None:
    result = fuse_candidate_channels(
        {"tag", "both"},
        {"body", "both"},
        strategy="two_tier",
    )

    assert result.candidate_ids == {"tag", "body", "both"}
    assert result.provenance["both"].matched_by_tags is True
    assert result.provenance["both"].matched_by_body is True
    assert result.provenance["both"].tier == 1
    assert result.provenance["body"].tier == 2


def test_adaptive_fallback_uses_body_only_below_tag_count_threshold() -> None:
    fallback = fuse_candidate_channels(
        {"tag"},
        {"body"},
        strategy="adaptive_fallback",
        fallback_max_tag_candidates=1,
    )
    tags_only = fuse_candidate_channels(
        {"tag", "second-tag"},
        {"body"},
        strategy="adaptive_fallback",
        fallback_max_tag_candidates=1,
    )

    assert fallback.candidate_ids == {"tag", "body"}
    assert fallback.body_fallback_used is True
    assert tags_only.candidate_ids == {"tag", "second-tag"}
    assert tags_only.body_fallback_used is False


def test_query_facets_handle_direct_questions_and_duration_phrases() -> None:
    assert infer_query_facets("Who is my doctor?") == {"who"}
    assert infer_query_facets("Where did I go and why?") == {"where", "why"}
    assert infer_query_facets("How long were we there?") == {"when"}
    assert infer_query_facets("How many books?") == {"what"}
    assert infer_query_facets("Did I mention HRT?") == set()


def test_facet_expansion_adds_only_matching_facets_as_tier_three() -> None:
    sessions = (
        SessionFeatures(
            "person",
            frozenset(),
            frozenset(),
            1,
            faceted_tag_paths=frozenset({"who:person/taylor"}),
        ),
        SessionFeatures(
            "place",
            frozenset(),
            frozenset(),
            1,
            faceted_tag_paths=frozenset({"where:location/brooklyn"}),
        ),
    )
    base = fuse_candidate_channels(set(), set(), strategy="two_tier")
    who_ids = facet_candidate_ids(sessions, infer_query_facets("Who is my partner?"))

    expanded = expand_candidates_by_facet(
        base,
        who_ids,
        max_base_candidates=0,
    )

    assert expanded.candidate_ids == {"person"}
    assert expanded.provenance["person"].matched_by_facet is True
    assert expanded.provenance["person"].tier == 3
    assert expanded.facet_expansion_used is True


def test_structural_expansion_preserves_existing_provenance() -> None:
    base = fuse_candidate_channels({"tag"}, {"body"}, strategy="two_tier")

    expanded = merge_candidate_expansion(base, {"body", "graph"})

    assert expanded.candidate_ids == {"tag", "body", "graph"}
    assert expanded.provenance["tag"].matched_by_tags is True
    assert expanded.provenance["body"].matched_by_body is True
    assert expanded.provenance["graph"].tier == 4
    assert expanded.provenance["graph"].matched_by_tags is False
