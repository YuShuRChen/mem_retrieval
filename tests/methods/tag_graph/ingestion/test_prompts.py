import unittest
from unittest.mock import patch
import json
import sys
import random
import copy
from collections.abc import Mapping as MappingABC

from src.methods.tag_graph.ingestion.prompts import (
    format_user_concept_prompt,
    format_assistant_concept_prompt,
    format_concept_mapping_prompt,
    format_group_resolution_prompt,
    format_group_resolution_repair_prompt,
    format_mapping_repair_prompt,
    filter_ontology_for_ingestion,
    select_mapping_ontology,
    OntologyPromptSelection,
    USER_CONCEPT_PROMPT,
    ASSISTANT_CONCEPT_PROMPT,
    CONCEPT_MAPPING_PROMPT,
    GROUP_RESOLUTION_PROMPT,
    MAPPING_ONTOLOGY_CANDIDATE_LIMIT,
    MAPPING_CHILDREN_PER_PARENT,
)
from src.methods.tag_graph.ingestion.canonical_reuse import ExistingTagMatch
from src.methods.tag_graph.ingestion.errors import (
    MappingValidationError,
    StructuralResponseError,
)

# Compatibility facade import for testing
from src.methods.tag_graph.prompts import (
    format_user_concept_prompt as old_user,
    format_assistant_concept_prompt as old_assistant,
    format_concept_mapping_prompt as old_mapping,
)


class CustomMapping(MappingABC):
    """Custom Mapping implementation to test Sequence[Mapping[str, object]] interface compliance."""
    def __init__(self, data):
        self._data = dict(data)
    def __getitem__(self, key):
        return self._data[key]
    def __iter__(self):
        return iter(self._data)
    def __len__(self):
        return len(self._data)


class TestPrompts(unittest.TestCase):
    def test_pass1_user_concept_prompt(self):
        p1 = format_user_concept_prompt("hello", "")
        self.assertIn("None", p1)
        self.assertIn("hello", p1)
        self.assertTrue(p1.endswith("hello\n"))

        p2 = format_user_concept_prompt("hello", "User: hi\nAssistant: hello")
        self.assertIn("User: hi\nAssistant: hello", p2)

        p3 = format_user_concept_prompt("café {mock_code}", "")
        self.assertIn("café {mock_code}", p3)

    def test_pass1_defines_preference_boundary(self):
        prompt = format_user_concept_prompt("test", "")
        self.assertIn("### Preference Classification", prompt)
        self.assertIn('"I prefer running to cycling."', prompt)
        self.assertIn('"Please keep your answers concise from now on."', prompt)
        self.assertIn('"Summarize this file in bullets."', prompt)
        self.assertIn("a current-task instruction, not a durable preference", prompt)
        self.assertIn("do not infer recurring scope when none is stated", prompt)

    def test_pass1_distinguishes_generic_from_source_specific_support(self):
        prompt = format_user_concept_prompt("test", "")
        self.assertIn('"Good luck!" -> `generic_encouragement`', prompt)
        self.assertIn('"Hello!" -> `generic_greeting`', prompt)
        self.assertIn('"non_memory_tags"', prompt)
        self.assertIn("At least one array must be non-empty", prompt)

    def test_pass2_assistant_concept_prompt(self):
        p1 = format_assistant_concept_prompt("hello", "東京")
        self.assertIn("hello", p1)
        self.assertIn("東京", p1)

    def test_pass3_concept_mapping_prompt(self):
        candidates = [
            {"id": "u1", "type": "fact", "category": "what", "content": "swimming", "evidence": "I like swimming"},
            {"id": "a1", "type": "preference", "category": "what", "content": "running", "evidence": "He likes running"}
        ]

        original_candidates = json.loads(json.dumps(candidates))
        tags = ["activity/swimming", "activity/running", "food/apple"]

        sel = select_mapping_ontology("I like swimming He likes running swimming running", tags)
        p1 = format_concept_mapping_prompt(candidates, selection=sel)

        self.assertIn("activity/running", p1)
        self.assertIn("activity/swimming", p1)
        self.assertNotIn("food/apple", p1)
        self.assertIn('"id": "u1"', p1)
        self.assertIn('"type": "preference"', p1)
        self.assertIn('"content": "running"', p1)
        self.assertNotIn('"evidence":', p1)
        self.assertEqual(candidates, original_candidates)

    def test_pass3_reserves_placeholder_components_and_teaches_explicit_absence(self):
        """A placeholder is not an encoding for a candidate's real negation.

        This is a provider-free contract test: it pins the general Pass 3
        instruction and synthetic example, while the live Gemma canary tests
        whether a provider follows it.
        """
        prompt = CONCEPT_MAPPING_PROMPT
        lowered = " ".join(prompt.lower().split())

        self.assertIn("every slash-separated component must be substantive", lowered)
        self.assertIn("no component may equal `none`, `unknown`, or `n_a`", lowered)
        self.assertIn("not representations of negation, absence, or uncertainty", lowered)
        self.assertIn("do not infer absence or uncertainty", lowered)
        self.assertIn("rina is not currently a member of any clubs", lowered)
        self.assertIn("membership/rina/no_current_club_membership", lowered)

    def test_mapping_placeholder_repair_is_specific_only_to_placeholder_errors(self):
        placeholder = format_mapping_repair_prompt(
            base_prompt="base",
            error=StructuralResponseError(
                "Candidate u1 Tag contains an empty placeholder component: "
                "membership/rina/clubs/none"
            ),
        )
        self.assertIn("reserved placeholder component", placeholder.lower())
        self.assertIn("do not use `none`, `unknown`, or `n_a` as any component", placeholder.lower())
        self.assertIn("substantive relationship", placeholder.lower())

        unrelated = format_mapping_repair_prompt(
            base_prompt="base",
            error=StructuralResponseError("Candidate u1 Tag must have depth 2-6: role"),
        )
        self.assertNotIn("reserved placeholder component", unrelated.lower())

    def test_mapping_structured_repair_is_candidate_local_and_never_truncates(self):
        candidates = [
            {
                "id": "u1",
                "type": "event",
                "category": "what",
                "content": "Ari walks the dog every morning for one hour",
            },
            {
                "id": "u2",
                "type": "fact",
                "category": "what",
                "content": "unrelated candidate",
            },
        ]
        error = MappingValidationError(
            "path_too_deep",
            "Candidate u1 returned 7 path components",
            candidate_id="u1",
            rejected_tag="activity/ari/dog/walk/every/morning/one_hour",
            component_count=7,
        )

        prompt = format_mapping_repair_prompt(
            base_prompt="base",
            error=error,
            candidates=candidates,
        )

        self.assertIn("Issue code: path_too_deep", prompt)
        self.assertIn("Rejected candidate ID: u1", prompt)
        self.assertIn("activity/ari/dog/walk/every/morning/one_hour", prompt)
        self.assertIn("Ari walks the dog every morning for one hour", prompt)
        self.assertNotIn("unrelated candidate", prompt)
        self.assertIn("Do not mechanically truncate", prompt)

    def test_mapping_brace_repair_requests_literal_path(self):
        prompt = format_mapping_repair_prompt(
            base_prompt="base",
            error=MappingValidationError(
                "placeholder_syntax",
                "Candidate u1 used braces",
                candidate_id="u1",
                rejected_tag="activity/{person}",
            ),
            candidates=[
                {
                    "id": "u1",
                    "type": "activity",
                    "category": "what",
                    "content": "Sam runs",
                }
            ],
        )

        self.assertIn("Issue code: placeholder_syntax", prompt)
        self.assertIn("literal lowercase slash-separated ontology path", prompt)
        self.assertIn("Do not use braces", prompt)

    def test_pass3_normalization_contrast_examples_present(self):
        """Gate 3 / R2 (recommendation-6): Pass 3's mapping prompt must teach
        the normalized/faithful distinction with contrastive examples, per
        docs/recommendation_6_tag_fragmentation_methodology.txt Section 33.

        Gate 2 found Cohort A (long, case-first-singleton) proposed tags were
        overly_literal in 100%/45%/52% of cases across gpt-oss/gemma/
        qwen3-small, vs 0% in the ordinary-control cohort in all three. All
        sampled Cohort A tags identified as overly literal remained overly
        literal after Pass 4. This is a provider-free structural test: it
        can only confirm the prompt contains the required guidance, never
        that a live model will follow it (Section 41/42) -- live conformance
        is a Gate 5 pilot question.

        This test is expected to FAIL until the approved prompt addition is
        implemented (Gate 4). It intentionally does not hard-code the exact
        wording of that addition -- only the structural/semantic properties
        Section 33 requires -- so design wording stays a review decision,
        not something baked into the test unreviewed.
        """
        prompt = CONCEPT_MAPPING_PROMPT

        # A dedicated section teaching the normalized/literal distinction,
        # distinct from the pre-existing "Tag Construction" / "Retrieval
        # Distinguishability" guidance. Sliced to end at the NEXT heading, so
        # later sections (which already mention some of these terms) cannot
        # satisfy these assertions in the section's place.
        self.assertIn("### Normalization", prompt)
        start = prompt.index("### Normalization")
        next_heading = prompt.find("\n### ", start + len("### Normalization"))
        normalization_section = prompt[start:] if next_heading == -1 else prompt[start:next_heading]
        lowered = normalization_section.lower()

        # Contrastive structure, not just keyword presence: each of the four
        # Section-33 categories must appear as its own labeled contrast, and
        # there must be multiple worked example mappings (not just prose).
        self.assertIn("normalized and faithful", lowered)
        self.assertIn("literal but faithful", lowered)
        self.assertIn("normalized but lossy", lowered)
        self.assertTrue(
            "invented" in lowered or "unsupported abstraction" in lowered,
            "must warn against invented/unsupported abstraction, not just literalness",
        )
        self.assertGreaterEqual(
            normalization_section.count("->"), 4,
            "must show multiple worked example mappings, not describe the rule only in prose",
        )
        self.assertTrue(
            "retrieval-relevant meaning" in lowered and "surface wording" in lowered,
            "must state the central rule: preserve retrieval-relevant meaning, not surface wording",
        )

        # The section must tie normalization explicitly back to the
        # safety-relevant categories Gate 2 found being dropped (participant,
        # direction, relationship, condition, quantity, temporal), not leave
        # that link only to the older "Meaning Preservation" section.
        for term in ("participant", "direction", "relationship", "condition", "quantity", "temporal"):
            self.assertIn(
                term, lowered,
                f"Normalization section must explicitly protect {term!r} "
                "when shortening a candidate into a tag",
            )

        # Pass 3 remains strictly one-to-one -- the frozen architectural
        # invariant (methodology Section 3 / Part VI R2) that this
        # remediation must not touch.
        self.assertIn("exactly one retrieval-oriented ontology", prompt)

    def test_pass1_splits_independent_predicates_not_coordinated_objects(self):
        """Prompt-finalization round: Pass 1's atomicity rule must teach the
        predicate-vs-coordination distinction (multiple independently
        retrievable relationships get split; coordinated objects/attributes/
        outcomes/modifiers within ONE relationship do not), with a worked
        contrast example. Also confirms rule 7 no longer contradicts this --
        an earlier draft's "do not combine ... attributes into one concept"
        directly conflicted with keeping coordinated attributes together
        (e.g. "The car is comfortable and reliable"); rule 7 now carries an
        explicit carve-out for coordinated values within one relationship.
        Lock-in, not a red test.
        """
        prompt = USER_CONCEPT_PROMPT
        lowered = " ".join(prompt.lower().split())
        self.assertIn("predicate-argument relationship", lowered)
        self.assertIn(
            "coordinated objects, attributes, outcomes, or modifiers", lowered
        )
        # The worked contrast: two independent relationships split, one
        # relationship with coordinated objects does not.
        self.assertIn("flowers represent growth and remind", lowered)
        self.assertIn("flowers represent growth and beauty", lowered)
        # Rule 7's carve-out resolving the contradiction with rule 3's
        # coordination guidance.
        self.assertIn("do not split solely because the wording contains a conjunction", lowered)
        self.assertIn(
            "coordinated arguments, values, outcomes, or modifiers may remain together",
            lowered,
        )

    def test_pass2_memory_worthiness_requires_specific_proposition(self):
        """Prompt-finalization round: Pass 2's memory-worthiness boundary
        must require a specific proposition, not merely an identifiable
        referent -- a conventional acknowledgement/congratulation/apology/
        encouragement stays non-memory even when context identifies what it
        concerns. Also confirms the "Great choice." example is unconditional
        (no "unless"-style ambiguity left for the model to resolve), that the
        place-attribute example is a factual, undebatable proposition rather
        than a subjective evaluation that could itself be argued as
        conventional, and that an explicit grammatical subject is NOT
        required -- an imperative/recommendation with an implied,
        context-resolvable participant still qualifies (this was a real
        overreach in an earlier draft that required a "subject-predicate"
        proposition and would have wrongly excluded recommendations like
        "Charge it overnight."). Lock-in, not a red test.
        """
        prompt = ASSISTANT_CONCEPT_PROMPT
        lowered = " ".join(prompt.lower().split())
        self.assertIn("memory-worthy only when it contributes a specific", lowered)
        self.assertIn(
            "remains non-memory even when previous context identifies what it concerns",
            lowered,
        )
        # Must NOT require an explicit grammatical subject -- that was the
        # rejected, overly narrow "subject-predicate" wording.
        self.assertIn("an explicit grammatical subject is not required", lowered)
        self.assertNotIn("assert an explicit subject-predicate proposition", lowered)
        # The imperative contrast example must be present and resolve to a
        # real concept, not non-memory.
        self.assertIn('"charge it overnight."', lowered)
        charge_idx = lowered.index('"charge it overnight."')
        self.assertIn("a real concept", lowered[charge_idx:charge_idx + 120])
        # "Great choice." must resolve unconditionally to non-memory -- no
        # "unless it asserts something specific" left for the model to judge.
        self.assertIn('"great choice."', lowered)
        self.assertNotIn("unless it asserts something specific", lowered)
        great_choice_idx = lowered.index('"great choice."')
        # The very next non-whitespace content after the example must be the
        # unconditional classification, not a conditional clause.
        following = lowered[great_choice_idx:great_choice_idx + 200]
        self.assertIn("politeness_or_acknowledgement", following)
        # The place example is a factual proposition, not the previous
        # subjective "Seattle is lovely" (which was in tension with treating
        # "Great choice." as non-memory).
        self.assertIn("seattle's light rail reaches the airport", lowered)
        self.assertNotIn("seattle is lovely", lowered)

    def test_pass3_maps_each_candidate_independently(self):
        """Prompt-finalization round: Pass 3 must explicitly forbid borrowing
        a participant, entity, relationship, condition, or detail from a
        neighboring candidate when normalizing the candidate being mapped --
        directly targeting the observed cross-candidate contamination
        (e.g. Tim/John). Also confirms the corrected opinion-holder example
        (which preserves the opinion holder, unlike an earlier draft that
        dropped it) and the emotion-with-named-affect example (which names
        the specific emotion rather than folding it into an unnamed outcome).
        Lock-in, not a red test.
        """
        prompt = CONCEPT_MAPPING_PROMPT
        lowered = " ".join(prompt.lower().split())
        self.assertIn("### map each candidate independently", lowered)
        self.assertIn(
            "must never supply a participant, entity, relationship, condition, or detail",
            lowered,
        )
        # The corrected book/opinion example preserves the opinion holder as
        # the CORRECT answer; the earlier draft's participant-losing form
        # ("book_attribute/...") may still appear, but only as an explicitly
        # marked incorrect alternative, never as the recommended mapping.
        self.assertIn("opinion/tim/the_name_of_the_wind/great", lowered)
        self.assertIn(
            "not `book/the_name_of_the_wind` or `book_attribute/the_name_of_the_wind/great`",
            lowered,
        )
        # The emotion example names the specific emotion.
        self.assertIn("emotion/john/pride/teammate_success", lowered)
        self.assertNotIn("emotion/john/teammate_success/opportunity_creation", lowered)
        # The final pre-return checklist is present and includes the
        # ordinary-path/no-preference-prefix rule that mirrors validation.py.
        self.assertIn("### before returning each mapping", lowered)
        self.assertIn("2 to 6 components", lowered)
        self.assertNotIn("2 to 4 components", lowered)
        self.assertIn("does not begin with `preference/`", lowered)

    def test_pass4_prefers_separate_partitions_over_lossy_merge_without_guaranteeing_success(self):
        """Prompt-finalization round: for the closed-set case where no
        allowed path faithfully represents multiple candidates, Pass 4 is
        told to prefer keeping them in separate partitions rather than being
        told to prefer an unresolvable validation failure -- but this is a
        preference, not a guaranteed-to-succeed fallback.

        The wording must NOT claim this fallback always succeeds, and must
        NOT pair it with an unconditional "always return valid output, never
        fail validation" requirement -- both are false in the rare case
        where two candidates carry an identical unfaithful Pass 3 proposed
        tag: separate partitions would then collide under the no-duplicate-
        tag rule, and no instruction can satisfy every rule simultaneously.
        The prompt instead states plainly that Pass 4 cannot repair an
        unresolvable closed set Pass 3 already produced, without also
        demanding the impossible. Lock-in, not a red test.
        """
        prompt = GROUP_RESOLUTION_PROMPT
        lowered = " ".join(prompt.lower().split())
        self.assertIn(
            "a tag that is faithful for only some assigned candidates is not a valid merge",
            lowered,
        )
        self.assertIn(
            "keep candidates separate whenever distinct supplied paths permit a valid separation",
            lowered,
        )
        self.assertIn("never invent a replacement or perform a lossy merge", lowered)
        self.assertIn("cannot repair an unresolvable closed set produced by pass 3", lowered)
        self.assertIn("when uncertain whether two candidates are equivalent, prefer separate partitions", lowered)
        # Must NOT tell the model to prefer a validation failure -- that was
        # the earlier rejected design.
        self.assertNotIn("validation failure is preferable", lowered)
        # Must NOT overclaim the fallback always produces valid output, and
        # must NOT pair it with an unconditional never-fail-validation
        # requirement -- both are contradicted by the identical-proposed-tag
        # edge case acknowledged above.
        self.assertNotIn("structurally valid fallback", lowered)
        self.assertNotIn("must not intentionally fail validation", lowered)
        self.assertNotIn("must still return valid output", lowered)
        # Still closed-set and one-candidate-to-one-partition -- unchanged
        # architectural invariants this round must not touch.
        self.assertIn("exactly one resolution object", lowered)
        self.assertIn("must not invent, broaden, alter, or rename any tag path", lowered)

    def test_group_resolution_repair_prompt_surfaces_error_and_sorted_allowed_paths(self):
        from src.methods.tag_graph.ingestion.errors import StructuralResponseError
        from src.methods.tag_graph.ingestion.tag_grouping import build_tag_resolution_groups

        proposed = [
            {"candidate_id": "u1", "candidate_content": "pottery is calming", "candidate_type": "fact", "category": "what", "tag": "activity/pottery_calming"},
            {"candidate_id": "u2", "candidate_content": "pottery is relaxing", "candidate_type": "fact", "category": "what", "tag": "activity/pottery_relaxing"},
        ]
        current_tags = ["activity/pottery_relaxing", "activity/pottery_soothing"]
        groups = build_tag_resolution_groups(proposed_mappings=proposed, current_tags=current_tags)
        self.assertEqual(len(groups), 1)
        group = groups[0]

        base_prompt = format_group_resolution_prompt(group=group, proposed_mappings=proposed)
        error = StructuralResponseError(
            "reuse_existing selected tag 'activity/pottery_studio' not in group existing alternatives "
            "{'activity/pottery_relaxing', 'activity/pottery_soothing'}"
        )

        repaired = format_group_resolution_repair_prompt(
            base_prompt=base_prompt,
            group=group,
            error=error,
            proposed_mappings=proposed,
        )

        # The original prompt is preserved verbatim, with repair feedback appended.
        self.assertTrue(repaired.startswith(base_prompt))
        self.assertIn(str(error), repaired)

        # Allowed paths are listed in sorted order, not response order.
        existing_idx = repaired.index("Allowed existing paths:")
        proposed_idx = repaired.index("Allowed proposed paths:")
        existing_block = repaired[existing_idx:proposed_idx]
        expected_existing = sorted(alt.tag for alt in group.existing_alternatives)
        self.assertEqual(
            [line.removeprefix("- ") for line in existing_block.splitlines() if line.startswith("- ")],
            expected_existing,
        )
        proposed_block = repaired[proposed_idx:]
        expected_proposed = sorted(group.proposed_tags)
        self.assertEqual(
            [line.removeprefix("- ") for line in proposed_block.splitlines() if line.startswith("- ")],
            expected_proposed + [
                "u1: activity/pottery_calming",
                "u2: activity/pottery_relaxing",
            ],
        )
        self.assertIn("Candidate-local proposed paths:", repaired)

    def test_group_resolution_repair_prompt_explains_structured_duplicate(self):
        from src.methods.tag_graph.ingestion.errors import GroupResolutionValidationError
        from src.methods.tag_graph.ingestion.tag_grouping import build_tag_resolution_groups

        proposed = [
            {"candidate_id": "u1", "candidate_content": "monthly price", "candidate_type": "fact", "category": "what", "tag": "price/4_99_usd"},
            {"candidate_id": "u2", "candidate_content": "one-time price", "candidate_type": "fact", "category": "what", "tag": "price/4_99_usd_once"},
        ]
        group = build_tag_resolution_groups(
            proposed_mappings=proposed,
            current_tags=["price/4_99_usd"],
        )[0]
        base_prompt = format_group_resolution_prompt(
            group=group,
            proposed_mappings=proposed,
        )
        error = GroupResolutionValidationError(
            "duplicate_final_path",
            "Duplicate final tag in resolution response: 'price/4_99_usd'",
            selected_tag="price/4_99_usd",
            candidate_ids=["u2"],
        )

        repaired = format_group_resolution_repair_prompt(
            base_prompt=base_prompt,
            group=group,
            error=error,
            proposed_mappings=proposed,
        )

        self.assertIn("Validation issue: duplicate_final_path", repaired)
        self.assertIn("Merge those candidates into one partition only if", repaired)
        self.assertIn("Otherwise keep them separate", repaired)
        self.assertIn('"closed_set_conflict"', repaired)
        self.assertIn('"candidate_ids": ["u1", "u2"]', repaired)
        self.assertIn("instead of inventing a path or performing a lossy merge", repaired)

    def test_pass3_intermediary_match_includes_bounded_children(self):
        tags = [
            "activity/exercise/running",
            "activity/exercise/swimming",
            "activity/recreation/hiking",
            "food/sushi",
        ]
        filtered = filter_ontology_for_ingestion("exercise routine", "", tags)
        self.assertIn("activity/exercise", filtered)
        self.assertIn("activity/exercise/running", filtered)
        self.assertIn("activity/exercise/swimming", filtered)
        self.assertNotIn("activity/recreation/hiking", filtered)
        self.assertNotIn("food/sushi", filtered)

    def test_pass3_excludes_preference_index_paths_from_ontology(self):
        candidates = [
            {"id": "u1", "type": "preference", "category": "what", "content": "prefers running", "evidence": "I prefer running"}
        ]
        tags = ["activity/running", "preference/activity/running", "preference/running"]

        filtered = filter_ontology_for_ingestion("I prefer running", "", tags)
        sel = select_mapping_ontology("I prefer running prefers running", tags)
        prompt = format_concept_mapping_prompt(candidates, selection=sel)
        ontology_section = prompt.split("Existing ontology candidates:", 1)[1].split("Memory candidates:", 1)[0]

        self.assertIn("activity/running", filtered)
        self.assertFalse(any(tag.startswith("preference/") for tag in filtered))
        self.assertIn("activity/running", ontology_section)
        self.assertNotIn("preference/activity/running", ontology_section)
        self.assertNotIn("preference/running", ontology_section)

    def test_exact_regression_fixtures(self):
        p1 = format_user_concept_prompt("test", "User: prev")
        expected_user = USER_CONCEPT_PROMPT.format(history="User: prev", text_user="test")
        self.assertEqual(p1, expected_user)

        p2 = format_assistant_concept_prompt("user", "assist")
        expected_assist = ASSISTANT_CONCEPT_PROMPT.format(text_user="user", text_assistant="assist")
        self.assertEqual(p2, expected_assist)

    def test_compatibility_import_matches(self):
        candidates = [{"id": "u1", "type": "fact", "category": "what", "content": "swimming", "evidence": "I like swimming"}]
        tags = ["activity/swimming"]

        self.assertEqual(format_user_concept_prompt("u", "h"), old_user("u", "h"))
        self.assertEqual(format_assistant_concept_prompt("u", "a"), old_assistant("u", "a"))

        sel3 = select_mapping_ontology("u a swimming", tags)
        prod_mapping = format_concept_mapping_prompt(candidates, selection=sel3)
        facade_mapping = old_mapping(candidates, tags, "u", "a")
        self.assertEqual(facade_mapping, prod_mapping)

    def test_dependency_isolation(self):
        for mod_name in list(sys.modules.keys()):
            if mod_name.startswith("src.methods.tag_graph.ingestion.prompts"):
                mod = sys.modules[mod_name]
                for name, value in getattr(mod, "__dict__", {}).items():
                    if hasattr(value, "__name__"):
                        self.assertFalse(value.__name__.startswith("src.evaluations"))
                        self.assertFalse(value.__name__.startswith("src.methods.tag_graph.notes"))

    def test_pass3_include_likely_equivalents_with_reason_labels(self):
        tags = ["activity/pottery_calming", "activity/pottery_relaxing"]
        sel_m = select_mapping_ontology("pottery relaxation", tags)
        self.assertTrue(len(sel_m.likely_matches) > 0)
        self.assertIn("family:relax", sel_m.likely_matches[0].reasons)

        p3 = format_concept_mapping_prompt([{"id": "u1", "type": "activity", "category": "what", "content": "pottery relaxation"}], selection=sel_m)
        self.assertIn("Likely equivalent or related existing paths:", p3)
        self.assertIn("activity/pottery_calming [family:relax, token:pottery]", p3)

    def test_pottery_relaxation_retrieves_variants(self):
        tags = ["activity/pottery_calming", "activity/pottery_relaxing", "activity/pottery_relaxation"]
        sel = select_mapping_ontology("pottery relaxation", tags)
        self.assertIn("activity/pottery_calming", sel.paths)
        self.assertIn("activity/pottery_relaxing", sel.paths)
        self.assertIn("activity/pottery_relaxation", sel.paths)

    def test_forest_variants_discoverable(self):
        tags = ["topic/forest", "topic/forests"]
        sel = select_mapping_ontology("exploring the forest", tags)
        self.assertIn("topic/forest", sel.paths)
        self.assertIn("topic/forests", sel.paths)

    def test_preference_and_alias_paths_excluded(self):
        tags = ["activity/running", "preference/activity/running", "alias:activity/running"]
        sel = select_mapping_ontology("running", tags)
        self.assertIn("activity/running", sel.paths)
        self.assertNotIn("preference/activity/running", sel.paths)
        self.assertNotIn("alias:activity/running", sel.paths)

    def test_limits_and_child_bounds_honored(self):
        tags = ["activity"] + [f"activity/child_{i}" for i in range(100)]
        sel_m = select_mapping_ontology("activity", tags)
        self.assertLessEqual(len(sel_m.paths), MAPPING_ONTOLOGY_CANDIDATE_LIMIT)

    def test_ancestors_remain_present_for_selected_deep_paths(self):
        tags = ["animal/mammal/fox/red"]
        sel = select_mapping_ontology("red fox", tags, limit=10)
        self.assertIn("animal", sel.paths)
        self.assertIn("animal/mammal", sel.paths)
        self.assertIn("animal/mammal/fox", sel.paths)
        self.assertIn("animal/mammal/fox/red", sel.paths)

    def test_formatting_does_not_mutate_inputs(self):
        cand = [{"id": "u1", "type": "fact", "category": "what", "content": "running"}]
        cand_copy = copy.deepcopy(cand)
        tags = ["activity/running"]
        tags_copy = copy.deepcopy(tags)
        sel = select_mapping_ontology("running", tags)
        format_concept_mapping_prompt(cand, selection=sel)
        self.assertEqual(cand, cand_copy)
        self.assertEqual(tags, tags_copy)

    def test_facades_return_exact_list_selection_paths(self):
        tags = ["activity/running", "food/apple"]
        sel_m = select_mapping_ontology("running", tags)
        fac_m = filter_ontology_for_ingestion("running", "", tags)
        self.assertEqual(fac_m, list(sel_m.paths))

    def test_likely_matches_and_paths_bounded_total(self):
        tags = [f"activity/task_{i}" for i in range(100)]
        sel = select_mapping_ontology("task", tags, limit=10)
        self.assertLessEqual(len(sel.paths), 10)
        self.assertTrue(all(m.tag in sel.paths for m in sel.likely_matches))

    def test_exact_and_strong_matches_survive_capacity_pressure(self):
        tags = ["activity/running"] + [f"activity/unrelated_{i}" for i in range(50)]
        sel = select_mapping_ontology("running", tags, limit=5)
        self.assertIn("activity/running", sel.paths)

    def test_paths_selected_by_multiple_mechanisms_appear_once(self):
        tags = ["activity/running"]
        sel = select_mapping_ontology("running", tags)
        self.assertEqual(len(sel.paths), len(set(sel.paths)))

    def test_exact_prompt_path_rendering_parity_pass3(self):
        tags = ["activity/swimming", "activity/running"]
        sel_m = select_mapping_ontology("swimming", tags)
        p3 = format_concept_mapping_prompt([{"id": "u1", "type": "fact", "category": "what", "content": "swimming"}], selection=sel_m)

        section_p3 = p3.split("Existing ontology candidates:", 1)[1].split("Memory candidates:", 1)[0]
        rendered_paths_p3 = tuple(line.strip()[2:] for line in section_p3.strip().split("\n") if line.strip().startswith("- "))
        self.assertEqual(rendered_paths_p3, sel_m.paths)

    def test_child_expansion_ordering_and_bounds(self):
        parent_tag = "activity/sports"
        target_tag = "activity/sports/soccer"
        ancestor_tag = "activity"
        child_tags = [f"activity/sports/child_{i:02d}" for i in range(15)]

        tags = [ancestor_tag, parent_tag, target_tag] + child_tags

        # Limit 3: Allocates target and ancestors ONLY; NO child expansion happens
        sel3 = select_mapping_ontology("soccer", tags, limit=3)
        self.assertEqual(set(sel3.paths), {ancestor_tag, parent_tag, target_tag})
        self.assertFalse(any(p.startswith("activity/sports/child_") for p in sel3.paths))

        # Limit 15: Target, ancestors, plus child expansion bounded by MAPPING_CHILDREN_PER_PARENT (8 total children under parent)
        sel15 = select_mapping_ontology("soccer", tags, limit=15)
        expected_child_expanded = set(child_tags[:MAPPING_CHILDREN_PER_PARENT - 1])
        expected_selected_set = {ancestor_tag, parent_tag, target_tag} | expected_child_expanded
        self.assertEqual(set(sel15.paths), expected_selected_set)
        self.assertEqual(sel15.paths, tuple(sorted(expected_selected_set)))

        # Verify direct child count under parent matches MAPPING_CHILDREN_PER_PARENT (8)
        direct_children = [p for p in sel15.paths if p.startswith("activity/sports/")]
        self.assertEqual(len(direct_children), MAPPING_CHILDREN_PER_PARENT)
        self.assertEqual(tuple(sorted(direct_children)), tuple(sorted([target_tag] + list(expected_child_expanded))))

    def test_likely_matches_subset_of_unique_paths(self):
        tags = ["activity/pottery_relaxing", "activity/pottery_calming"]
        sel = select_mapping_ontology("pottery relaxation", tags)

        self.assertEqual(len(sel.likely_matches), len({m.tag for m in sel.likely_matches}))
        for i in range(len(sel.likely_matches) - 1):
            m1 = sel.likely_matches[i]
            m2 = sel.likely_matches[i + 1]
            self.assertTrue((m1.score > m2.score) or (m1.score == m2.score and m1.tag <= m2.tag))

        for m in sel.likely_matches:
            self.assertIn(m.tag, sel.paths)
