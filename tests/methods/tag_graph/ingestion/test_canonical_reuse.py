"""Unit tests for canonical_reuse module."""

import pytest
import random
from src.methods.tag_graph.ingestion.canonical_reuse import (
    CANONICAL_ROOT_ALIASES,
    COMPARISON_LEXEME_FAMILIES,
    GENERIC_ROOT_TOKENS,
    PLURAL_EXCEPTION_MAP,
    UNCHANGED_PLURAL_WORDS,
    _is_valid_tag_syntax,
    _singularize_word,
    canonicalize_tag_root,
    comparison_tokens,
    tag_comparison_tokens,
    rank_existing_tag_matches,
    is_suspicious_new_tag,
)
from src.methods.tag_graph.ingestion.validation import validate_tag_path
from src.methods.tag_graph.ingestion.errors import StructuralResponseError


def test_frozen_policy_constants():
    # Freeze exact dictionary and set contents
    assert CANONICAL_ROOT_ALIASES == {"time": "temporal"}
    assert COMPARISON_LEXEME_FAMILIES == {
        "relax": frozenset({
            "relax", "relaxed", "relaxes", "relaxing", "relaxation",
            "calm", "calming", "calmness",
        }),
        "forest": frozenset({"forest", "forests"}),
        "make": frozenset({"make", "makes", "made", "making"}),
    }
    assert GENERIC_ROOT_TOKENS == frozenset({
        "entity", "topic", "fact", "constraint", "goal", "reason", "preference",
        "action", "event", "temporal", "location", "attribute", "recommendation",
        "solution_step", "explanation", "comparison", "conclusion", "reference",
        "claim", "activity", "person", "quantity", "state", "time", "object",
        "concept",
    })
    assert UNCHANGED_PLURAL_WORDS == frozenset({
        "series", "species", "chassis", "corps", "means", "status",
    })
    assert PLURAL_EXCEPTION_MAP == {
        "heroes": "hero",
        "potatoes": "potato",
        "tomatoes": "tomato",
        "echoes": "echo",
        "torpedoes": "torpedo",
        "vetoes": "veto",
        "dominoes": "domino",
        "volcanoes": "volcano",
        "movies": "movie",
        "cookies": "cookie",
        "selfies": "selfie",
        "brownies": "brownie",
        "smoothies": "smoothie",
        "zombies": "zombie",
        "rookies": "rookie",
        "calories": "calorie",
        "quizzes": "quiz",
        "statuses": "status",
        "buses": "bus",
        "gases": "gas",
    }


def test_canonicalize_tag_root_basic():
    tag, changed = canonicalize_tag_root("time/yesterday")
    assert tag == "temporal/yesterday"
    assert changed is True

    tag, changed = canonicalize_tag_root("temporal/yesterday")
    assert tag == "temporal/yesterday"
    assert changed is False

    tag, changed = canonicalize_tag_root("time/range/0800_1200")
    assert tag == "temporal/range/0800_1200"
    assert changed is True

    tag, changed = canonicalize_tag_root("activity/time_management")
    assert tag == "activity/time_management"
    assert changed is False

    assert canonicalize_tag_root("animal") == ("animal", False)
    assert canonicalize_tag_root("invalid") == ("invalid", False)


@pytest.mark.parametrize("malformed_path", [
    "",
    "   ",
    " time/yesterday ",
    "n/a",
    "none",
    "unknown",
    "time/",
    "/time",
    "time//yesterday",
    "time/yesterday.",
    "time/yesterday/a/b/c/d/e/f",
    "#who",
    "category:who",
    "time/..",
    "invalid..path",
    "experience/fishing/none",
    "experience/fishing/unknown",
    "experience/fishing/n_a",
    "experience/fishing/n/a",
])
def test_canonicalize_tag_root_and_validator_parity_malformed(malformed_path: str):
    # Malformed canonicalization must return byte-for-byte unchanged with changed=False
    tag, changed = canonicalize_tag_root(malformed_path)
    assert tag == malformed_path
    assert changed is False

    # Parity test: _is_valid_tag_syntax matches validate_tag_path raising StructuralResponseError
    assert _is_valid_tag_syntax(malformed_path) is False
    with pytest.raises(StructuralResponseError):
        validate_tag_path(malformed_path)


@pytest.mark.parametrize("valid_path", [
    "temporal/yesterday",
    "activity/hiking",
    "animal",
    "fact/a.b",
    "topic/x_y",
    "time/range/0800_1200",
    "activity/john/metal_detecting/found_coins/multiple_times",
    "action/make_plate",
])
def test_validator_syntax_parity_valid(valid_path: str):
    assert _is_valid_tag_syntax(valid_path) is True
    validate_tag_path(valid_path)


def test_comparison_tokens_unification_casefolding_punctuation():
    # German Eszett case-folding equality
    assert comparison_tokens("Straße") == comparison_tokens("STRASSE")
    assert "strasse" in comparison_tokens("Straße")

    t_relax = comparison_tokens("relax")
    t_relaxing = comparison_tokens("Relaxing")
    t_relaxation = comparison_tokens("RELAXATION")
    t_calming = comparison_tokens("calming")

    assert "fam:relax" in t_relax
    assert "fam:relax" in t_relaxing
    assert "fam:relax" in t_relaxation
    assert "fam:relax" in t_calming

    t_forest = comparison_tokens("forest")
    t_forests = comparison_tokens("forests")
    assert "fam:forest" in t_forest
    assert "fam:forest" in t_forests

    t_make = comparison_tokens("make")
    t_made = comparison_tokens("made")
    t_making = comparison_tokens("making")
    assert "fam:make" in t_make
    assert "fam:make" in t_made
    assert "fam:make" in t_making

    t_ascii_amp = comparison_tokens("pottery&relaxing")
    assert "pottery" in t_ascii_amp and "fam:relax" in t_ascii_amp

    t_em_dash = comparison_tokens("pottery—relaxing")
    assert "pottery" in t_em_dash and "fam:relax" in t_em_dash


def test_comparison_tokens_distinct_concepts():
    # Negation distinction
    t_allows = comparison_tokens("allows_dogs")
    t_nodogs = comparison_tokens("no_dogs")
    assert "no" not in t_allows
    assert "allows" not in t_nodogs

    # Quantity distinction
    t_count3 = comparison_tokens("house_count_3")
    t_count4 = comparison_tokens("house_count_4")
    assert "3" in t_count3 and "4" not in t_count3
    assert "4" in t_count4 and "3" not in t_count4

    # Creativity vs relaxation distinction
    t_creative = comparison_tokens("pottery_creative")
    t_relaxing = comparison_tokens("pottery_relaxing")
    assert "creative" in t_creative and "fam:relax" not in t_creative
    assert "creative" not in t_relaxing and "fam:relax" in t_relaxing

    # Mountain specificity distinction
    t_hiking = comparison_tokens("activity/hiking")
    t_mountains = comparison_tokens("activity/hiking/mountains")
    assert "mountains" not in t_hiking
    assert "mountains" in t_mountains


def test_non_fragmenting_plurals():
    t_houses = comparison_tokens("houses")
    assert t_houses == frozenset({"houses", "house"})

    t_cases = comparison_tokens("cases")
    assert t_cases == frozenset({"cases", "case"})

    t_gases = comparison_tokens("gases")
    assert t_gases == frozenset({"gases", "gas"})

    t_boxes = comparison_tokens("boxes")
    assert t_boxes == frozenset({"boxes", "box"})

    t_berries = comparison_tokens("berries")
    assert t_berries == frozenset({"berries", "berry"})

    t_movies = comparison_tokens("movies")
    assert t_movies == frozenset({"movies", "movie"})

    t_cookies = comparison_tokens("cookies")
    assert t_cookies == frozenset({"cookies", "cookie"})

    t_series = comparison_tokens("series")
    assert t_series == frozenset({"series"})

    t_species = comparison_tokens("species")
    assert t_species == frozenset({"species"})


@pytest.mark.parametrize("plural,singular", list(PLURAL_EXCEPTION_MAP.items()))
def test_parameterized_plural_exception_map_complete(plural: str, singular: str):
    assert _singularize_word(plural) == [singular]
    assert comparison_tokens(plural) == frozenset({plural, singular})


@pytest.mark.parametrize("word", list(UNCHANGED_PLURAL_WORDS))
def test_parameterized_unchanged_plural_words_complete(word: str):
    assert _singularize_word(word) == []
    assert comparison_tokens(word) == frozenset({word})


def test_family_member_words_do_not_double_count_in_jaccard():
    for existing, proposed in [
        ("topic/forests", "topic/forest"),
        ("topic/makes", "topic/make"),
        ("topic/relaxes", "topic/relax"),
        ("activity/exploring_forests", "activity/exploring_forest"),
    ]:
        matches = rank_existing_tag_matches("text", [existing], proposed_tag=proposed)
        if "exploring" in existing:
            assert matches[0].score == 7_500
            assert is_suspicious_new_tag(proposed, matches) is True
        else:
            assert len(matches) == 0 or matches[0].score < 6_000
            assert is_suspicious_new_tag(proposed, matches) is False


def test_at_most_one_derived_surface_form_and_family_keys_excluded():
    words = [
        "houses", "cases", "gases", "boxes", "berries", "movies", "cookies",
        "series", "species", "heroes", "potatoes", "tomatoes", "echoes",
        "quizzes", "statuses", "selfies", "brownies", "smoothies",
        "forests", "activities", "cities", "categories", "stories",
        "relaxing", "relaxation", "calming", "making",
    ]
    for w in words:
        singulars = _singularize_word(w)
        assert len(singulars) <= 1, f"Word {w!r} produced multiple derived surface forms: {singulars}"
        assert all(not s.startswith("fam:") for s in singulars), f"Word {w!r} included family key in surface forms: {singulars}"


@pytest.mark.parametrize("root", list(GENERIC_ROOT_TOKENS))
def test_parameterized_all_generic_roots_exclusion(root: str):
    existing_tag = f"{root}/relaxation"
    proposed_tag = f"{root}/calming"
    res = rank_existing_tag_matches("relaxation", [existing_tag], proposed_tag=proposed_tag)
    assert len(res) == 0 or res[0].score < 6_000, f"Generic root {root!r} failed exclusion: {res}"
    assert is_suspicious_new_tag(proposed_tag, res) is False, f"Generic root {root!r} triggered suspicious tag"


def test_exact_vs_partial_ranking_in_one_competing_result_set():
    current = ["activity/pottery_calming", "activity/pottery_relaxing", "activity/pottery_relaxation"]
    res = rank_existing_tag_matches("pottery relaxation", current, proposed_tag="activity/pottery_relaxation")
    assert len(res) == 3
    assert res[0].tag == "activity/pottery_relaxation"
    assert res[0].score == 10_000
    assert res[0].reasons == ("exact_match",)
    assert res[1].score < 10_000


def test_strong_pair_limit_behavior_with_distractors():
    current = [
        "fact/sky_color",
        "activity/pottery_relaxing",
        "attribute/weather_sunny",
    ]
    res_l1 = rank_existing_tag_matches("pottery relaxation", current, proposed_tag="activity/pottery_relaxation", limit=1)
    assert len(res_l1) == 1
    assert res_l1[0].tag == "activity/pottery_relaxing"

    current_two = [
        "fact/sky_color",
        "activity/pottery_relaxing",
        "attribute/weather_sunny",
        "activity/pottery_calming",
    ]
    res_l2 = rank_existing_tag_matches("pottery relaxation", current_two, proposed_tag="activity/pottery_relaxation", limit=2)
    assert len(res_l2) == 2
    assert set(m.tag for m in res_l2) == {"activity/pottery_relaxing", "activity/pottery_calming"}


def test_proposed_tag_none_for_pass3():
    res = rank_existing_tag_matches("pottery relaxation", ["activity/pottery_relaxing"], proposed_tag=None)
    assert len(res) == 1
    assert res[0].score == 6_000
    assert res[0].reasons == ("family:relax", "token:pottery")


def test_exact_score_bands_and_reasons():
    # Band 1: 10_000
    m1 = rank_existing_tag_matches("yesterday", ["temporal/yesterday"], proposed_tag="time/yesterday")
    assert len(m1) == 1 and m1[0].score == 10_000 and m1[0].reasons == ("exact_match",)

    # Band 2: 9_000
    m2 = rank_existing_tag_matches("make plate", ["action/make_plate"], proposed_tag="action/make-plate")
    assert len(m2) == 1 and m2[0].score == 9_000 and m2[0].reasons == ("exact_token_sequence",)

    # Band 3: 7_500
    m3 = rank_existing_tag_matches("pottery relaxation", ["activity/pottery_relaxing"], proposed_tag="activity/pottery_calming")
    assert len(m3) == 1 and m3[0].score == 7_500 and m3[0].reasons == ("same_root", "family:relax", "token:pottery")

    # Band 4: 6_500
    m4 = rank_existing_tag_matches("mountain hiking", ["activity/mountain_hiking"], proposed_tag="activity/trail_mountain_hiking")
    assert len(m4) == 1 and m4[0].score == 6_500 and m4[0].reasons == ("same_root", "token:hiking", "token:mountain", "high_jaccard")

    # Band 5: 6_000
    m5 = rank_existing_tag_matches("pottery relaxation", ["action/pottery_relaxing"], proposed_tag="fact/pottery_calming")
    assert len(m5) == 1 and m5[0].score == 6_000 and m5[0].reasons == ("family:relax", "token:pottery")

    # Band 6: 4_000
    m6 = rank_existing_tag_matches("music jazz", ["activity/music"], proposed_tag="activity/music/jazz")
    assert len(m6) == 1 and m6[0].score == 4_000 and m6[0].reasons == ("same_root", "parent_child_relationship")

    # Band 7: 3_999
    shared_tokens = "_".join([f"token{i}" for i in range(8)])
    m7 = rank_existing_tag_matches("text", [f"attribute/{shared_tokens}"], proposed_tag=f"fact/{shared_tokens}")
    assert len(m7) == 1 and m7[0].score == 3_999


def test_observed_forest_and_made_plate_and_pottery_ranking_pairs():
    m_forest = rank_existing_tag_matches("exploring the forest", ["activity/exploring_forests"], proposed_tag="activity/exploring_forest")
    assert len(m_forest) == 1 and m_forest[0].score == 7_500
    assert is_suspicious_new_tag("activity/exploring_forest", m_forest) is True

    m_made = rank_existing_tag_matches("made a plate", ["action/made_plate"], proposed_tag="action/make_plate")
    assert len(m_made) == 1 and m_made[0].score == 7_500
    assert is_suspicious_new_tag("action/make_plate", m_made) is True

    m_pottery = rank_existing_tag_matches("pottery relaxation", ["activity/pottery_relaxing"], proposed_tag="activity/pottery_calming")
    assert len(m_pottery) == 1 and m_pottery[0].score == 7_500
    assert is_suspicious_new_tag("activity/pottery_calming", m_pottery) is True


def test_quantity_3_vs_4():
    res_qty = rank_existing_tag_matches("3 houses", ["quantity/house_count_4"], proposed_tag="quantity/house_count_3")
    assert len(res_qty) == 1 and res_qty[0].score == 6_500
    assert is_suspicious_new_tag("quantity/house_count_3", res_qty) is True


def test_preference_and_alias_exclusion():
    tags = [
        "preference/activity/pottery_relaxing",
        "alias:activity/pottery_relaxing",
        "activity/pottery_relaxing",
    ]
    res = rank_existing_tag_matches("pottery relaxation", tags, proposed_tag="activity/pottery_relaxation")
    assert len(res) == 1 and res[0].tag == "activity/pottery_relaxing"


def test_root_alias_duplicate_collapse_both_orders():
    # Forward order
    res_fwd = rank_existing_tag_matches("yesterday", ["time/yesterday", "temporal/yesterday"], proposed_tag="time/yesterday")
    assert len(res_fwd) == 1 and res_fwd[0].tag == "temporal/yesterday"

    # Reverse order
    res_rev = rank_existing_tag_matches("yesterday", ["temporal/yesterday", "time/yesterday"], proposed_tag="time/yesterday")
    assert len(res_rev) == 1 and res_rev[0].tag == "temporal/yesterday"


def test_input_immutability():
    relevance_text = "pottery relaxation"
    current_tags = ["activity/pottery_relaxing", "activity/pottery_calming"]
    proposed_tag = "activity/pottery_relaxation"

    orig_relevance = str(relevance_text)
    orig_current = current_tags.copy()
    orig_proposed = str(proposed_tag)

    matches = rank_existing_tag_matches(relevance_text, current_tags, proposed_tag=proposed_tag)
    is_suspicious_new_tag(proposed_tag, matches)

    assert relevance_text == orig_relevance
    assert current_tags == orig_current
    assert proposed_tag == orig_proposed


def test_limit_boundaries():
    tags = ["activity/pottery_relaxing", "activity/pottery_calming"]
    assert rank_existing_tag_matches("pottery", tags, proposed_tag="activity/pottery", limit=0) == []
    assert rank_existing_tag_matches("pottery", tags, proposed_tag="activity/pottery", limit=-1) == []

    res1 = rank_existing_tag_matches("pottery", tags, proposed_tag="activity/pottery", limit=1)
    assert len(res1) == 1

    res10 = rank_existing_tag_matches("pottery", ["activity/pottery_relaxing"], proposed_tag="activity/pottery", limit=10)
    assert len(res10) == 1


def test_rank_existing_tag_matches_determinism():
    tags = [
        "activity/pottery_creative",
        "activity/pottery_relaxing",
        "activity/pottery_calming",
        "temporal/yesterday",
    ]
    res1 = rank_existing_tag_matches("pottery relaxation", tags, proposed_tag="activity/pottery_relaxation")

    shuffled = tags.copy()
    random.seed(42)
    random.shuffle(shuffled)
    res2 = rank_existing_tag_matches("pottery relaxation", shuffled, proposed_tag="activity/pottery_relaxation")

    assert [m.tag for m in res1] == [m.tag for m in res2]
    assert [m.score for m in res1] == [m.score for m in res2]
    assert [m.reasons for m in res1] == [m.reasons for m in res2]


def test_negative_ranking_outcomes_distinct_concepts():
    res_creative = rank_existing_tag_matches("creative pottery", ["activity/pottery_relaxing"], proposed_tag="activity/pottery_creative")
    assert is_suspicious_new_tag("activity/pottery_creative", res_creative) is False

    res_dogs = rank_existing_tag_matches("allows dogs", ["constraint/no_dogs"], proposed_tag="constraint/allows_dogs")
    assert is_suspicious_new_tag("constraint/allows_dogs", res_dogs) is False

    res_name = rank_existing_tag_matches("alice", ["person/alicia"], proposed_tag="person/alice")
    assert is_suspicious_new_tag("person/alice", res_name) is False

    res_hike = rank_existing_tag_matches("hiking in mountains", ["activity/hiking"], proposed_tag="activity/hiking/mountains")
    assert len(res_hike) > 0 and res_hike[0].score == 4_000
    assert is_suspicious_new_tag("activity/hiking/mountains", res_hike) is False


def test_compare_canonical_tag_pair_score_bands_field_parity():
    from src.methods.tag_graph.ingestion.canonical_reuse import (
        _score_tag_pair_core,
        compare_canonical_tag_pair,
        rank_existing_tag_matches,
    )

    # Band 10,000: Identical tag
    t1_10k, t2_10k = "activity/swimming", "activity/swimming"
    p_10k = compare_canonical_tag_pair(t1_10k, t2_10k)
    p_10k_sym = compare_canonical_tag_pair(t2_10k, t1_10k)
    r_10k = rank_existing_tag_matches("", [t2_10k], proposed_tag=t1_10k)
    assert p_10k is not None and len(r_10k) == 1 and p_10k == p_10k_sym
    assert p_10k.left_tag == "activity/swimming" and p_10k.right_tag == "activity/swimming"
    assert p_10k.score == 10_000 and r_10k[0].score == 10_000
    assert p_10k.reasons == r_10k[0].reasons == ("exact_match",)

    # Band 9,000: Exact token sequence match across hyphen/underscore syntax
    t1_9k, t2_9k = "activity/pottery_calming", "activity/pottery-calming"
    p_9k = compare_canonical_tag_pair(t1_9k, t2_9k)
    p_9k_sym = compare_canonical_tag_pair(t2_9k, t1_9k)
    r_9k = rank_existing_tag_matches("", [t2_9k], proposed_tag=t1_9k)
    assert p_9k is not None and len(r_9k) == 1 and p_9k == p_9k_sym
    assert p_9k.left_tag == "activity/pottery-calming" and p_9k.right_tag == "activity/pottery_calming"
    assert p_9k.score == 9_000 and r_9k[0].score == 9_000
    assert p_9k.reasons == r_9k[0].reasons == ("exact_token_sequence",)

    # Band 7,500: Same root + family match + additional token match
    t1_7k5, t2_7k5 = "activity/pottery_calming_class", "activity/pottery_relaxing_class"
    p_7k5 = compare_canonical_tag_pair(t1_7k5, t2_7k5)
    p_7k5_sym = compare_canonical_tag_pair(t2_7k5, t1_7k5)
    r_7k5 = rank_existing_tag_matches("", [t2_7k5], proposed_tag=t1_7k5)
    assert p_7k5 is not None and len(r_7k5) == 1 and p_7k5 == p_7k5_sym
    assert p_7k5.left_tag == min(t1_7k5, t2_7k5) and p_7k5.right_tag == max(t1_7k5, t2_7k5)
    assert p_7k5.score == 7_500 and r_7k5[0].score == 7_500
    assert p_7k5.reasons == r_7k5[0].reasons == ("same_root", "family:relax", "token:class", "token:pottery")

    # Band 6,500: Same root + high jaccard (>= 0.5)
    t1_6k5, t2_6k5 = "activity/pottery_studio_class", "activity/pottery_studio_group"
    p_6k5 = compare_canonical_tag_pair(t1_6k5, t2_6k5)
    p_6k5_sym = compare_canonical_tag_pair(t2_6k5, t1_6k5)
    r_6k5 = rank_existing_tag_matches("", [t2_6k5], proposed_tag=t1_6k5)
    assert p_6k5 is not None and len(r_6k5) == 1 and p_6k5 == p_6k5_sym
    assert p_6k5.left_tag == min(t1_6k5, t2_6k5) and p_6k5.right_tag == max(t1_6k5, t2_6k5)
    assert p_6k5.score == 6_500 and r_6k5[0].score == 6_500
    assert p_6k5.reasons == r_6k5[0].reasons
    assert "high_jaccard" in p_6k5.reasons

    # Band 6,000: Cross-root + family match + additional non-root token match
    t1_6k, t2_6k = "activity/pottery_relaxing_morning_session", "hobby/pottery_calming_evening_workout"
    p_6k = compare_canonical_tag_pair(t1_6k, t2_6k)
    p_6k_sym = compare_canonical_tag_pair(t2_6k, t1_6k)
    r_6k = rank_existing_tag_matches("", [t2_6k], proposed_tag=t1_6k)
    assert p_6k is not None and len(r_6k) == 1 and p_6k == p_6k_sym
    assert p_6k.left_tag == min(t1_6k, t2_6k) and p_6k.right_tag == max(t1_6k, t2_6k)
    assert p_6k.score == 6_000 and r_6k[0].score == 6_000
    assert p_6k.reasons == r_6k[0].reasons

    # Band 4,000: Parent-child relationship match
    t1_4k, t2_4k = "activity/hiking/mountains", "activity/hiking"
    score_4k, reasons_4k = _score_tag_pair_core(t1_4k, t2_4k, relevance_text="")
    r_4k = rank_existing_tag_matches("", [t2_4k], proposed_tag=t1_4k)
    p_4k = compare_canonical_tag_pair(t1_4k, t2_4k)
    p_4k_sym = compare_canonical_tag_pair(t2_4k, t1_4k)
    assert score_4k == 4_000 and len(r_4k) == 1 and r_4k[0].score == 4_000
    assert p_4k is not None and p_4k.score == 4_000 and p_4k == p_4k_sym
    assert p_4k.left_tag == min(t1_4k, t2_4k) and p_4k.right_tag == max(t1_4k, t2_4k)
    assert p_4k.reasons == r_4k[0].reasons == tuple(reasons_4k)
    assert "parent_child_relationship" in r_4k[0].reasons

    # Band 3,999: Sub-threshold match cap (4 shared non-root tokens across different roots)
    t1_3999, t2_3999 = "activity/alpha_beta_gamma_delta_one", "hobby/alpha_beta_gamma_delta_two"
    score_3999, reasons_3999 = _score_tag_pair_core(t1_3999, t2_3999, relevance_text="")
    p_3999 = compare_canonical_tag_pair(t1_3999, t2_3999)
    p_3999_sym = compare_canonical_tag_pair(t2_3999, t1_3999)
    r_3999 = rank_existing_tag_matches("", [t2_3999], proposed_tag=t1_3999)
    assert score_3999 == 3_999
    assert p_3999 is not None and p_3999.score == 3_999 and p_3999 == p_3999_sym
    assert p_3999.left_tag == min(t1_3999, t2_3999) and p_3999.right_tag == max(t1_3999, t2_3999)
    assert len(r_3999) == 1 and r_3999[0].score == 3_999
    assert r_3999[0].reasons == p_3999.reasons
