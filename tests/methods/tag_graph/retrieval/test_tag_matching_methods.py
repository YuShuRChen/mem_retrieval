from dataclasses import dataclass

from src.methods.tag_graph.retrieval.filtering import SessionFeatures
from src.methods.tag_graph.retrieval.tag_candidates import build_tag_nodes
from src.methods.tag_graph.retrieval.tag_matching import (
    TAG_MATCHING_CONFIGS,
    TAG_NORMALIZATION_CONFIGS,
    expand_query_with_wordnet,
    match_tagged_units,
    rank_leaf_level_matches,
    rank_tag_matches,
)
from src.methods.tag_graph.token_comparison import comparison_tokens_with_rules


@dataclass(frozen=True)
class TaggedUnit:
    unit_id: str
    tag_text: str


def test_configurable_comparison_rules_are_isolated() -> None:
    assert comparison_tokens_with_rules(
        "museums", plurals=False, progressive_verbs=False, lexical_families=False
    ) == {"museums"}
    assert comparison_tokens_with_rules(
        "museums", plurals=True, progressive_verbs=False, lexical_families=False
    ) == {"museums", "museum"}
    assert comparison_tokens_with_rules(
        "listening", plurals=False, progressive_verbs=True, lexical_families=False
    ) == {"listening", "listen"}
    assert "fam:relax" in comparison_tokens_with_rules(
        "calm", plurals=False, progressive_verbs=False, lexical_families=True
    )


def test_tag_overlap_recovers_plural_and_verb_forms_independently() -> None:
    units = (
        TaggedUnit("museum", "location metropolitan museum"),
        TaggedUnit("music", "activity listening music"),
        TaggedUnit("other", "weather forecast"),
    )

    exact, _ = match_tagged_units(
        "Which museums did I listen to?",
        units,
        config=TAG_NORMALIZATION_CONFIGS["exact"],
    )
    plural, _ = match_tagged_units(
        "Which museums did I listen to?",
        units,
        config=TAG_NORMALIZATION_CONFIGS["plural"],
    )
    verb, _ = match_tagged_units(
        "Which museums did I listen to?",
        units,
        config=TAG_NORMALIZATION_CONFIGS["verb"],
    )
    combined, matches = match_tagged_units(
        "Which museums did I listen to?",
        units,
        config=TAG_NORMALIZATION_CONFIGS["morphological"],
    )

    assert exact == frozenset()
    assert plural == {"museum"}
    assert verb == {"music"}
    assert combined == {"museum", "music"}
    assert matches["museum"] == {"museums"}
    assert matches["music"] == {"listen"}


def test_wordnet_expansion_adds_reproducible_semantic_aliases() -> None:
    expanded = expand_query_with_wordnet("Who is my partner?")
    assert expanded.startswith("Who is my partner?")
    assert "spouse" in expanded


def test_hybrid_ranking_keeps_literal_and_semantic_tag_candidates() -> None:
    sessions = (
        SessionFeatures(
            "literal",
            frozenset(),
            frozenset(),
            1,
            faceted_tag_paths=frozenset({"what:relationship/partner/alex"}),
        ),
        SessionFeatures(
            "semantic",
            frozenset(),
            frozenset(),
            1,
            faceted_tag_paths=frozenset({"what:relationship/spouse/sam"}),
        ),
    )

    ranked = rank_tag_matches(
        "Who is my partner?",
        build_tag_nodes(sessions),
        config=TAG_MATCHING_CONFIGS["hybrid_specificity"],
        limit=5,
    )

    reached = {unit for candidate in ranked for unit in candidate.session_ids}
    assert reached == {"literal", "semantic"}


def test_level_aggregation_distinguishes_spread_from_concentrated_matches() -> None:
    sessions = (
        SessionFeatures(
            "spread",
            frozenset(),
            frozenset(),
            1,
            faceted_tag_paths=frozenset({"what:food/apple/paris"}),
        ),
        SessionFeatures(
            "concentrated",
            frozenset(),
            frozenset(),
            1,
            faceted_tag_paths=frozenset({"what:apple_paris/detail"}),
        ),
    )
    nodes = build_tag_nodes(sessions)

    summed = rank_leaf_level_matches(
        "apple paris", nodes, aggregation="sum", limit=2
    )
    strongest = rank_leaf_level_matches(
        "apple paris", nodes, aggregation="best", limit=2
    )

    assert next(iter(summed[0].session_ids)) == "spread"
    assert next(iter(strongest[0].session_ids)) == "concentrated"
