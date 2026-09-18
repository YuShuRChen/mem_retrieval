# Canonical tag reuse implementation plan

## Purpose

This document is an implementation-ready specification for fixing ontology
fragmentation in the four-pass TagGraph ingestion pipeline. It is intentionally
detailed enough for an implementation agent to complete the entire change,
including tests, observability, cache/version handling, and documentation,
without requiring a second round of design work.

The implementation must improve reuse of semantically equivalent ontology
paths while preserving meaningful differences. It must not optimize the
singleton rate by collapsing distinct memories into broad tags.

## Repository-state precautions

This plan was written while the worktree already contained related extraction,
validation, evaluation, and documentation changes. The implementation agent
must begin with `git status --short` and preserve every pre-existing change.
In particular:

- do not reset, restore, delete, or overwrite unrelated modified/untracked
  files;
- do not delete or regenerate `artifacts/ingestion_evaluation`;
- do not edit files under `data/four_pass_ingestion`;
- do not stage, commit, push, or deploy unless separately requested;
- make code/file edits with the repository's normal patch workflow;
- run the existing focused suite before large refactors if the baseline is in
  doubt. At the time this plan was created, the relevant suite passed 360 tests
  and 10 subtests.

## Current problem

Passes 3 and 4 already instruct the model to reuse equivalent ontology paths,
but the final corpora still contain extensive fragmentation:

| Model | Unique final tags | Tags used once | Singleton rate |
| --- | ---: | ---: | ---: |
| Gemma | 9,282 | 6,997 | 75.38% |
| Qwen3-small | 16,009 | 13,081 | 81.71% |
| GPT-OSS | 17,722 | 15,194 | 85.74% |

These rates are not proof that every singleton is wrong. Concrete pairs in the
same Qwen conversation demonstrate genuine avoidable fragmentation:

- `activity/pottery_calming`, `activity/pottery_relaxing`, and
  `activity/pottery_relaxation` represent the same general fact that pottery is
  calming or relaxing;
- `time/yesterday` and `temporal/yesterday` have identical temporal meaning;
- `activity/exploring_forest` and `activity/exploring_forests` differ only by
  grammatical number.

The exact source turn:

> Yeah, I made it in pottery class yesterday. I love it! Pottery's so relaxing
> and creative. Have you tried it yet?

was represented differently by each model:

- Gemma: `activity/pottery/relaxing_creative`;
- Qwen: `activity/pottery_relaxing`, `activity/pottery_creative`, and
  `activity/pottery`;
- GPT-OSS: `attribute/pottery_relaxing` and
  `attribute/pottery_creative`.

Some distinctions must remain:

- `activity/pottery_creative` is not equivalent to
  `activity/pottery_relaxing`;
- `activity/pottery` is broader than `activity/pottery_relaxing`;
- `activity/hiking_mountains` may contain a useful setting modifier absent
  from `activity/hiking`;
- tags that differ in negation, quantity, condition, participant, relationship,
  time, place, or outcome must not be merged merely because their words are
  similar.

## Why the existing behavior fails

The current relevant code is:

- `src/methods/tag_graph/ingestion/prompts.py`
  - `select_relevant_ontology`
  - `filter_ontology_for_ingestion`
  - `filter_ontology_for_pruning`
  - `CONCEPT_MAPPING_PROMPT`
  - `PRUNING_PROMPT`
- `src/methods/tag_graph/ingestion/mapping.py`
- `src/methods/tag_graph/ingestion/pruning.py`
- `src/methods/tag_graph/ingestion/validation.py`
- `src/methods/tag_graph/ingestion/pipeline.py`

The main failure modes are:

1. `select_relevant_ontology` primarily relies on literal token overlap. It can
   find `pottery_relaxing` for text containing “pottery” but does not understand
   that “calming,” “relaxing,” and “relaxation” form a comparison family.
2. Top-level path names are unconstrained beyond syntax. The model can choose
   `time/...` on one turn and `temporal/...` on another.
3. Pass 4 sees only a bounded ontology subset. If candidate selection misses
   the equivalent tag, prompt instructions cannot make the model reuse it.
4. A newly created path carries no machine-checkable `reuse` versus `new`
   decision and no explanation of why nearby existing paths were rejected.
5. There is no post-Pass-4 collision check for suspicious new paths.
6. Existing metrics report candidate retention but not reuse, new-path
   creation, canonical rewrites, or collision-guard outcomes.

## Required outcome

After implementation:

1. A small allowlist of unambiguously equivalent root names is normalized
   deterministically.
2. Passes 3 and 4 receive better existing-path candidates using conservative
   lexical, morphological, and controlled synonym-family matching.
3. Pass 4 must explicitly declare whether each final path reuses an existing
   path or creates a new path.
4. New paths that remain suspiciously close to existing paths receive one
   focused collision decision before being accepted.
5. The collision decision may reuse an existing path or retain the new path,
   but it may never broaden or otherwise rewrite the new path without selecting
   a real existing alternative.
6. Every decision is validated, counted, and available in turn metrics/cache
   artifacts.
7. Old `four_pass_hierarchical_v1` output directories cannot resume under the
   new semantic policy.
8. The historical evaluation corpora under `data/four_pass_ingestion` and
   `artifacts/ingestion_evaluation` remain untouched. Quality changes are
   measured only in a clean future rerun.

## Non-goals and safety boundaries

Do not implement any of the following as part of this change:

- Do not rewrite existing historical note files or ontology files.
- Do not merge nodes across separate LoCoMo cases. Each case still owns its own
  ontology.
- Do not add embedding-model or network dependencies.
- Do not automatically merge general synonyms based only on a dictionary or
  similarity score.
- Do not stem or lemmatize the persisted canonical path. Normalization features
  are for candidate discovery unless explicitly listed as a safe root alias.
- Do not collapse parent/child concepts merely to increase reuse.
- Do not change Pass-1/Pass-2 source extraction semantics in this task.
- Do not change 5W category provenance. Multiple categories may intentionally
  point to one canonical semantic tag.
- Do not expose Python-generated `preference/...` mirror paths as semantic
  ontology candidates.
- Do not silently accept an ambiguous collision when the focused guard fails.
  Structural/provider retry behavior must remain strict.

## Design decisions that are already settled

The implementation agent must follow these decisions rather than inventing
alternatives.

### Deterministic rewriting is intentionally narrow

Create an extensible root-alias registry, but initially enable only aliases that
are proven safe in this repository:

```python
CANONICAL_ROOT_ALIASES = {
    "time": "temporal",
}
```

Do not initially add `people -> person`, `date -> temporal`,
`place -> location`, or other plausible aliases. Those may discard useful
ontology distinctions. Additional aliases require their own positive and
negative regression cases.

The safe rewrite changes only the first path component and leaves every other
component byte-for-byte unchanged after the existing transliteration step:

```text
time/yesterday                 -> temporal/yesterday
time/range/0800_1200           -> temporal/range/0800_1200
activity/time_management       -> activity/time_management
preference/time/yesterday      -> not processed as semantic vocabulary
```

### Morphology and synonym families are retrieval features, not merge rules

Use normalized lexical features to find comparison candidates. A match may
cause an existing tag to be shown to Pass 3, Pass 4, or the collision guard,
but may not itself rewrite the final tag.

The initial controlled comparison families are exactly:

```python
COMPARISON_LEXEME_FAMILIES = {
    "relax": frozenset({
        "relax", "relaxed", "relaxes", "relaxing", "relaxation",
        "calm", "calming", "calmness",
    }),
    "forest": frozenset({"forest", "forests"}),
    "make": frozenset({"make", "makes", "made", "making"}),
}
```

These families must be named and documented as candidate-discovery aids. They
must not be passed into final tag normalization as automatic equivalences.

### Existing-path reuse is preferred, not forced

The collision guard must retain a new path when the existing alternative loses
any explicit retrieval-relevant meaning, including:

- negation;
- quantity;
- condition or constraint;
- actor, recipient, owner, or relationship;
- direction or ordering;
- subtype or meaningful modifier;
- temporal or location detail;
- reason, purpose, or outcome.

### Pipeline version must change

This change modifies Python canonicalization behavior in addition to prompts.
Prompt hashes alone do not describe it. Introduce one shared constant:

```python
FOUR_PASS_PIPELINE_VERSION = "four_pass_hierarchical_v2"
```

Replace hardcoded `four_pass_hierarchical_v1` values used by LoCoMo, ATANT,
LongMemEval, the pipeline factory, manifest validation defaults, and relevant
tests. A v1 manifest must be rejected for resume under v2. Do not add v1 to a
compatibility allowlist for this migration.

## Implementation sequence

Complete all phases below before handing the change back. The phase boundaries
are for development and testing; they are not optional partial deliverables.

### File ownership and change inventory

Use this inventory as the scope allowlist. If implementation requires another
production file, first document why the listed owner cannot provide the
behavior; do not scatter duplicate helpers across convenient call sites.

| Phase | Production owner(s) | Required responsibility |
| --- | --- | --- |
| 1 | `ingestion/canonical_reuse.py` | Root aliases, comparison tokens, ranking, suspicious threshold |
| 2 | `ingestion/prompts.py` | Immutable ontology selection and prompt formatting from one snapshot |
| 3 | `ingestion/validation.py` | Pass-3/4 root normalization and cache-stable provenance |
| 4 | `ingestion/prompts.py`, `ingestion/validation.py`, `ingestion/pruning.py` | Strict Pass-4 decision schema, validation, token sizing, orchestration |
| 5 | `ingestion/collision_guard.py`, `ingestion/prompts.py`, `ingestion/pruning.py`, `ingestion/pipeline.py` | Focused guard prompt/validation/application and final post-guard consumers |
| 6 | `methods/tag_graph/ingestion/metrics.py`, `methods/tag_graph/ingestion/runtime.py`, `methods/tag_graph/ingestion/decision_audit.py` | Numeric aggregation, durable audit, and resume reconstruction |
| 7 | `ingestion/contracts.py`, `evaluations/ingestion/manifest.py`, `evaluations/ingestion/pipeline_factory.py`, the three benchmark runtime modules | One v2 version, five prompt hashes, preflight, cache/resume rejection |
| 9 | `evaluations/ingestion_canonical_reuse_quality.py`, `evaluations/ingestion_quality.py` | Pure canonical-reuse analysis plus existing-CLI integration |
| 10 | The four named documentation locations below | Exact implemented schemas, metrics, lifecycle, and migration notes |

`ingestion/stage_runner.py` and the prompt-cache implementation already expose
the required `cache_stage`, provider/model/pipeline, prompt-keying, validation,
delete-on-invalid-cache, and retry behavior. Do not modify either merely to add
the collision guard. Change them only if a specified test demonstrates a real
missing contract, and record that deviation in the handoff. Do not modify
Pass-1/2 extraction policy, historical data, deployment manifests, or email
behavior as part of this plan.

### Phase completion discipline

For every phase, implement the tests that define its boundaries at the same
time as the production code. A happy-path test or an assertion such as
`score >= 6_000` is not sufficient when the contract defines exact bands,
ceilings, ordering, rejection behavior, or metrics. Each phase must cover:

- the intended positive examples;
- the nearest negative or adversarial examples;
- exact boundary values and capacity limits;
- deterministic ordering under shuffled inputs;
- input immutability and failure atomicity;
- malformed values that are actually rejected by the production validator,
  rather than strings that only look malformed to the test author;
- retry/cache behavior when the phase crosses a model-call boundary;
- exact metric values and invariants, not only the presence of metric keys.

Do not duplicate a production grammar, enum, metric list, or version literal in
a second module merely to make a local test pass. Reuse one source of truth, or
add explicit parity tests when an import-cycle constraint makes sharing
impractical. A phase is complete only after its focused tests and every
affected existing ingestion test pass.

### Phase-by-phase handoff rule

The repository owner may explicitly request one phase at a time. In that case:

1. implement only the named phase and the tests/documentation required by that
   phase;
2. do not pre-implement later phases merely because their interfaces are shown
   here;
3. do not weaken or rewrite an accepted earlier phase unless a later phase
   exposes a failing integration test;
4. report every deliberate deviation from this document before coding it;
5. do not hand the phase back with TODOs, placeholder branches, skipped tests,
   or an assertion weaker than the specified invariant.

Reviewers must evaluate a phase against this written contract, not invent new
general-language examples after the phase satisfies its explicitly bounded
policy. New corpus evidence can create a later follow-up, but it is not grounds
for repeatedly moving the current phase's acceptance boundary.

### Global data and ordering conventions

Unless a phase states otherwise, all new code follows these conventions:

- Candidate order means the order in the grounded `candidates` or
  `proposed_mappings` input, never model response order.
- Ontology path order means canonical path string ascending after score and
  priority ties.
- Category dictionary order is `who`, `what`, `when`, `where`, `why`, `extra`.
  A merged mapping's `categories` list preserves first occurrence in grounded
  candidate order, matching current provenance behavior.
- Deduplication is exact after safe root canonicalization. Do not case-fold,
  stem, or family-normalize persisted paths for deduplication.
- Validators are atomic: build a temporary normalized value, finish every
  check, then replace the parsed response with `data.clear(); data.update(...)`.
  A rejected response must not expose partial mappings or `_metrics`.
- Pure selectors and formatters do not mutate candidate lists, ontology lists,
  mappings, nested dictionaries, or caller-owned sets.
- Empty work is a successful skip: no provider call, `cached=True` for the
  stage-level helper, empty mappings/tags, and zero/empty metrics according to
  the exact phase contract.
- All enums and schema keys are case-sensitive after surrounding whitespace is
  trimmed. Do not accept synonyms not listed in this document.
- Tests compare complete normalized objects and complete metric dictionaries
  whenever feasible; membership-only assertions are insufficient.

## Phase 1: Add a canonical reuse utility module

Checkpoint status: Phase 1 is already implemented in the current worktree and
its accepted policy is frozen by this section. An agent starting Phase 2 or
later must first run the Phase-1 focused test module, then consume its public
API without broadening morphology, changing score bands/reasons, or refactoring
its syntax policy. Only a failing integration invariant explicitly specified
later in this document authorizes a Phase-1 edit; report that edit separately.

The owned file is:

```text
src/methods/tag_graph/ingestion/canonical_reuse.py
```

Keep path-reuse logic out of `prompts.py` and `validation.py` so it can be unit
tested without formatting a prompt.

### Required public functions

Export the following names with these signatures. Private helper names may
vary, but callers and tests use this public API verbatim.

```python
CANONICAL_ROOT_ALIASES: Mapping[str, str]
COMPARISON_LEXEME_FAMILIES: Mapping[str, frozenset[str]]

def canonicalize_tag_root(tag: str) -> tuple[str, bool]:
    """Return (tag_with_canonical_root, changed)."""

def comparison_tokens(text: str) -> frozenset[str]:
    """Return conservative comparison tokens/family keys."""

def tag_comparison_tokens(tag: str) -> frozenset[str]:
    """Tokenize all semantic path components for candidate discovery."""

@dataclass(frozen=True)
class ExistingTagMatch:
    tag: str
    score: int
    reasons: tuple[str, ...]

def rank_existing_tag_matches(
    relevance_text: str,
    current_tags: Sequence[str],
    *,
    proposed_tag: str | None = None,
    limit: int = 8,
) -> list[ExistingTagMatch]:
    """Return deterministic, bounded semantic comparison candidates."""

def is_suspicious_new_tag(
    proposed_tag: str,
    matches: Sequence[ExistingTagMatch],
) -> bool:
    """Whether a new path needs focused collision review."""
```

### Root canonicalization requirements

`canonicalize_tag_root` must:

- accept an already transliterated/normalized semantic path;
- rewrite only the first component using `CANONICAL_ROOT_ALIASES`;
- preserve all remaining components and ordering;
- return `changed=False` when no rewrite occurs;
- leave empty or malformed paths for the existing validators to reject rather
  than trying to repair them;
- never process or synthesize `preference/...` mirror paths as canonical
  semantic paths.

Malformed-path coverage must include leading, trailing, and repeated slashes,
invalid punctuation, excessive depth, forbidden placeholder components, and
surrounding whitespace. For example, `time/`, `time//yesterday`,
`time/yesterday.`, and `time/a/b/c/d` must be returned byte-for-byte unchanged
with `changed=False`. A single component such as `animal` or `invalid` is not a
malformed example because root-level fallback tags are valid in this pipeline.

Retain the accepted private non-raising `_is_valid_tag_syntax` predicate in
`canonical_reuse.py`; importing `validation.py` from this dependency would
create the wrong dependency direction once validation imports root
canonicalization. Prevent drift with the existing parameterized parity test:
for every valid and invalid class listed above, `_is_valid_tag_syntax(path)`
must equal whether `validate_tag_path(path)` raises
`StructuralResponseError`. Any later edit to tag syntax must update that parity
matrix in the same commit. Future validator changes must not allow a malformed
alias-root path to be rewritten before rejection.

Callers must continue using `transliterate_tag`, `validate_tag_path`, and
`normalize_tag` in their existing order. The intended sequence is:

```text
model string
  -> transliterate_tag
  -> recover reserved preference prefix (existing behavior)
  -> canonicalize_tag_root
  -> validate_tag_path
  -> normalize_tag where currently required
```

### Comparison token requirements

`comparison_tokens` and `tag_comparison_tokens` must:

- case-fold and split on whitespace, slash, underscore, hyphen, and punctuation;
- include useful tokens from every tag component, not only the leaf;
- map members of a controlled family to its family key;
- provide conservative singular/plural comparison forms for ordinary trailing
  `s`/`es`/`ies` forms;
- not alter persisted tags;
- ignore generated `preference/...` paths and `alias:` entries;
- behave deterministically without third-party libraries.

Case-folding must be tested with a value for which `lower()` is insufficient,
such as `Straße` versus `STRASSE`. Punctuation coverage must include ASCII and
Unicode separators such as `&` and an em dash, not only commas and periods.

Plural comparison forms must not emit speculative word fragments merely to
include every possible suffix removal. At minimum:

- `houses` must compare with `house` and must not add `hous`;
- `cases` must compare with `case` and must not add `cas`;
- `boxes` must compare with `box` and must not add `boxe`;
- `berries` must compare with `berry`.

The accepted morphology scope is deliberately finite; do not turn this phase
into an English lemmatizer. Always retain the original surface token. Add at
most one derived surface token, plus a controlled `fam:*` key when applicable.
Use these exact policies:

- ordinary `...ies` uses `...y` as the default comparison form;
- known singular words ending in `...ie` use an explicit plural-to-singular
  exception map (for example `movies -> movie` and `cookies -> cookie`);
- unambiguous `...sses`, `...shes`, `...ches`, `...xes`, and `...zes` remove
  `es`;
- ordinary singular words ending in silent `e` and pluralized with `s` remove
  only the final `s` (`houses -> house`, `cases -> case`);
- ambiguous `...oes`, doubled-letter, invariant, and irregular forms use an
  explicit plural-to-singular exception map or remain unchanged;
- ordinary final `s` removes one `s`, except protected `ss`, `is`, `us`, and
  explicitly invariant words.

The exception map and invariant-word set are part of the scientific policy:
they must be named constants, documented next to the tokenizer, and every entry
must have a parameterized regression test. No token may produce two competing
derived guesses. The accepted Phase-1 implementation is not required to handle
every English noun or verb; do not keep expanding the exception map during
review based on arbitrary dictionary examples. Add a new exception only for an
observed corpus term or a term explicitly named in this plan, with a positive
and negative test. This boundary is intentional and prevents the review loop
that occurred while Phase 1 was being implemented.

Freeze the accepted Phase-1 policy to these exact constants; do not add or
remove entries while implementing later phases:

```python
PLURAL_EXCEPTION_MAP = {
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

UNCHANGED_PLURAL_WORDS = frozenset({
    "series", "species", "chassis", "corps", "means", "status",
})
```

The exact generic-root set excluded from “additional semantic token” evidence
is:

```python
GENERIC_ROOT_TOKENS = frozenset({
    "entity", "topic", "fact", "constraint", "goal", "reason",
    "preference", "action", "event", "temporal", "location",
    "attribute", "recommendation", "solution_step", "explanation",
    "comparison", "conclusion", "reference", "claim", "activity",
    "person", "quantity", "state", "time", "object", "concept",
})
```

Avoid an aggressive general-purpose stemmer. It can equate unrelated words and
would make tests and scientific interpretation harder.

### Match scoring requirements

The ranking must be deterministic and explainable. Use these integer score
bands and record reason labels so behavior is testable:

1. `10_000`: exact path after safe root normalization;
2. `9_000`: exact normalized component/lexeme sequence;
3. `7_500`: same canonical root, a controlled-family match, and at least one
   additional shared non-root semantic token;
4. `6_500`: same canonical root and non-root comparison-token Jaccard of at
   least 0.5;
5. `6_000`: a controlled-family match plus another shared non-root token;
6. `4_000`: direct parent/child around a strong matched path;
7. below `4_000`: weaker lexical overlap and bounded sibling expansion.

Do not let a shared generic root such as `activity`, `action`, `fact`, or
`person` count as the additional semantic token. `is_suspicious_new_tag`
must trigger when the best non-exact candidate scores at least `6_000`.
An exact safely root-normalized match must be handled deterministically
before a collision call.

Tie-break by canonical tag string. Do not use set iteration order.

The generic-root exclusion must be position-aware, not dependent only on a
partial vocabulary list: the actual first path component must never satisfy
the “additional shared non-root token” requirement. Relevance-text filtering
must also cover every legal generic concept root currently used by extraction,
including `entity`, `topic`, `fact`, `constraint`, `goal`, `reason`,
`preference`, `action`, `event`, `temporal`, `location`, `attribute`,
`recommendation`, `solution_step`, `explanation`, `comparison`, `conclusion`,
`reference`, and `claim`, plus established ontology roots such as `activity`,
`person`, `quantity`, and `state`. In particular, neither
`topic/relaxation -> topic/calming` nor
`goal/relaxation -> goal/calming` has an additional shared concept.

Words and generated singular forms that establish a controlled-family match
also cannot count a second time as the required additional token. A
family-only comparison must remain below the suspicious threshold. The weak
lexical-overlap band must be capped at `3_999` regardless of token count.
Its exact formula is `min(3_999, 2_000 + 500 * shared_token_count)`. A
candidate matching no positive band is omitted rather than returned with score
zero.

Reason labels and their tuple order are part of the deterministic public
contract. Emit applicable labels in this order: `exact_match` by itself;
`exact_token_sequence` by itself; otherwise `same_root` when applicable,
`parent_child_relationship` for the hierarchy band, sorted `family:<key>`
labels, sorted `token:<token>` labels, and finally `high_jaccard` for the
6,500 band. Do not rename these labels in later phases or prompt examples.

Detect a literal path parent/child relationship before applying the Jaccard
band. A parent/child pair receives the `4_000` hierarchy score and must not be
promoted to `6_500` merely because a one-token parent has Jaccard `0.5` with a
two-token child. For example, `activity/music` versus
`activity/music/jazz` is a comparison candidate, not a suspicious equivalent.

Define boundary behavior for `limit`: `limit <= 0` returns an empty list;
positive limits return at most that many unique canonical paths. Ranking must
not mutate `current_tags`, must collapse duplicate paths created by root
canonicalization deterministically, and must keep every returned reason tuple
stable across shuffled inputs.

At minimum, matching must rank the following as comparisons:

- `activity/pottery_relaxing` for “pottery relaxation”;
- `activity/pottery_calming` for “pottery is relaxing”;
- `activity/exploring_forests` for “exploring the forest”;
- `temporal/yesterday` for proposed `time/yesterday`;
- `action/made_plate` for proposed `action/make_plate`.

It must not claim automatic equivalence between:

- `activity/pottery_creative` and `activity/pottery_relaxing`;
- `activity/hiking` and `activity/hiking_mountains`;
- `constraint/allows_dogs` and `constraint/no_dogs`;
- `quantity/house_count_3` and `quantity/house_count_4`;
- `person/alice` and `person/alicia`.

Weak matches may still be returned as prompt candidates if space remains, but
only strong matches make `is_suspicious_new_tag` true.

## Phase 2: Improve ontology candidate selection

Update `src/methods/tag_graph/ingestion/prompts.py`.

### Refactor `select_relevant_ontology`

Retain its bounded ancestor/child behavior, but incorporate
`rank_existing_tag_matches` instead of relying only on `query_tokens` and
`tag_leaf_tokens`.

Requirements:

- Preserve filtering of `preference/...` and `alias:` paths.
- Preserve the total limits:
  - `MAPPING_ONTOLOGY_CANDIDATE_LIMIT = 48`;
  - `PRUNING_ONTOLOGY_CANDIDATE_LIMIT = 64`.
- Reserve space for the strongest semantic comparison candidates before
  filling the remaining capacity with ancestors and siblings.
- Always include necessary ancestors for selected deep paths when they fit.
- Continue bounding siblings by `MAPPING_CHILDREN_PER_PARENT` and
  `PRUNING_CHILDREN_PER_PARENT`.
- Ensure the exact proposed path, when it already exists, receives the highest
  priority in Pass 4.
- Ensure output ordering is deterministic.

Selection must have one explicit priority policy that is shared by mapping and
pruning: exact existing proposed path first, then strong semantic matches in
score/tie-break order, then required ancestors, then weaker lexical matches and
bounded siblings. Deduplicate before applying the final limit. A path must not
appear twice because it was selected both semantically and as an ancestor, and
an exact or strong match must not be evicted by sibling expansion.

The `paths` tuple in `OntologyPromptSelection` is the authoritative visible
ontology snapshot for both prompt rendering and response validation. Never
re-run selection inside the formatter or validator. Tests must parse the
rendered prompt and prove that the visible paths are exactly the paths passed
to validation, including at limits 0, 1, one below capacity, capacity, and one
above capacity. Selection and formatting must not mutate the ontology or query
inputs.

### Exact selection interfaces and algorithm

Implement one immutable selection object and two phase-specific entry points:

```python
@dataclass(frozen=True)
class OntologyPromptSelection:
    paths: tuple[str, ...]
    likely_matches: tuple[ExistingTagMatch, ...]

def select_mapping_ontology(
    relevance_text: str,
    current_tags: Sequence[str],
    *,
    limit: int = MAPPING_ONTOLOGY_CANDIDATE_LIMIT,
) -> OntologyPromptSelection: ...

def select_pruning_ontology(
    proposed_mappings: Sequence[Mapping[str, object]],
    current_tags: Sequence[str],
    *,
    limit: int = PRUNING_ONTOLOGY_CANDIDATE_LIMIT,
) -> OntologyPromptSelection: ...
```

Keep `filter_ontology_for_ingestion` and `filter_ontology_for_pruning` as
compatibility facades returning `list(selection.paths)`. Existing callers and
tests outside the ingestion package must not break merely because the internal
selection object was added.

Selection uses this exact procedure:

1. Normalize surrounding whitespace on current ontology strings, discard
   non-strings/empty strings, `preference/...`, `alias:...`, and malformed empty
   components, then apply safe root canonicalization. Deduplicate exact
   canonical paths.
2. Construct explicit and intermediary ontology nodes exactly as the existing
   `_ontology_nodes_and_children` helper does. Child sets and every subsequent
   iteration are sorted before use.
3. For Pass 3, call `rank_existing_tag_matches` once using the complete grounded
   relevance text and `proposed_tag=None`.
4. For Pass 4, process proposed mappings in original candidate order. For each
   mapping, build relevance text from `candidate_type`, `candidate_content`, and
   proposed `tag`; call `rank_existing_tag_matches` with that proposed tag and
   a per-mapping limit of 8. If the same existing path is returned for multiple
   proposals, retain the match with the highest score; on an equal score retain
   the match from the earliest proposed mapping. Do not union reason labels
   from different comparisons because that would make the explanation refer to
   no single comparison.
5. Select target paths in four passes, never evicting an earlier pass:
   - exact safely normalized matches (`10_000`), ordered by earliest proposed
     position and canonical tag;
   - other strong matches (`>= 6_000`), ordered by score descending, earliest
     proposed position, then canonical tag;
   - missing ancestors of selected exact/strong targets;
   - parent/child and weak matches (`< 6_000`), followed by the legacy literal
     leaf-overlap and bounded-sibling candidates.
6. Adding a target costs one unique path. Ancestors are added root-to-parent in
   the selected target's priority order only while capacity remains. A tight
   limit must retain the exact/strong target itself even when all of its
   ancestors do not fit. Weak targets never displace exact/strong targets or
   their already selected ancestors.
7. Expand direct children only for selected targets/ancestors, at most the
   existing `children_per_parent` value per parent. Rank children by literal
   relevance-token overlap descending and canonical child path ascending.
8. Stop at the exact unique-path limit. `limit <= 0` produces two empty tuples.
   `paths` is finally stored in canonical path ascending order for stable prompt
   rendering. `likely_matches` contains only selected ranked matches, ordered by
   score descending and canonical path, and every likely-match tag must occur
   exactly once in `paths`.

The selection function must not use an unordered set/dict traversal as a
tie-break. Add a 100-shuffle determinism test containing duplicate aliases,
intermediary nodes, equal-scoring siblings, exact anchors, and preference/alias
noise.

Do not increase the ontology prompt limits merely to hide poor ranking.

### Add structured comparison information to prompts

Do not present every existing tag as one undifferentiated comma-separated
string. Include a compact `Likely equivalent or related existing paths` section
before the broader ontology section.

Each entry must include the path and deterministic reason labels, for
example:

```text
- activity/pottery_calming [same_root, family:relax, token:pottery]
- activity/pottery_relaxation [same_root, family:relax, token:pottery]
```

The reasons are diagnostic hints, not proof of equivalence. The prompt must say
that related, broader, narrower, negated, quantified, or differently modified
paths must remain separate.

Refactor formatting so selection happens once per request and the same visible
set is passed to the validator. Use the one `OntologyPromptSelection` contract
defined in the preceding subsection; do not redeclare a formatter-local copy.

Then use helpers such as:

```python
select_mapping_ontology(...)
select_pruning_ontology(...)
format_concept_mapping_prompt(..., selection=selection)
format_pruning_prompt(..., selection=selection)
```

Do not run selection twice and risk prompt/validator disagreement.

The formatter signatures are exactly the following and return only the prompt
string; the orchestrating stage function owns selection:

```python
def format_concept_mapping_prompt(
    candidates: Sequence[Mapping[str, object]],
    *,
    selection: OntologyPromptSelection,
) -> str: ...

def format_pruning_prompt(
    proposed_mappings: Sequence[Mapping[str, object]],
    *,
    selection: OntologyPromptSelection,
) -> str: ...
```

Do not keep an optional `selection=None` path in production after call sites
are migrated; that would preserve the double-selection failure mode. If a
compatibility facade must compute a selection for external tests, give it a
different wrapper name and test equivalence explicitly.

For each Pass-3 batch, `map_concepts` constructs `relevance_text` by stripping
and joining, in this order, `user_text`, `assistant_text`, then each current
batch candidate's `content` in candidate order; empty fields are omitted. It
calls `select_mapping_ontology` exactly once and passes that result to the
formatter. For Pass 4, `prune_mappings` calls `select_pruning_ontology` exactly
once for the complete proposed-mapping sequence. Remove the old positional
`tags`, `user_text`, and `assistant_text` formatter parameters after migrating
all call sites and tests. The compatibility facades are the two
`filter_ontology_*` functions, not alternate production prompt formatters.

The Pass-4 prompt's compact proposed-mapping input must include exactly:

```json
{
  "candidate_id": "u1",
  "candidate_type": "attribute",
  "candidate_content": "pottery is relaxing",
  "tag": "activity/pottery_calming"
}
```

Candidate content is grounded Pass-1/2 output, not the full conversation. It is
required so the model can distinguish creative versus relaxing, quantities,
negation, and meaningful modifiers. Categories are not model-authoritative and
must not be requested in the response.

Reason rendering must be deterministic, must not duplicate reason labels, and
must escape or serialize path text through the existing prompt mechanism. The
likely-match subsection counts toward the same total visible-path limit; it is
not a second unbounded copy of ontology data. Negated, quantified, and
parent/child candidates may be shown for comparison, but the wording must not
label them equivalent or direct the model to reuse them.

## Phase 3: Apply safe root canonicalization in validation

Update `src/methods/tag_graph/ingestion/validation.py`.

### Pass 3

In `validate_mapping_response_generator`:

1. transliterate the model tag as today;
2. recover a reserved model-generated `preference/...` prefix as today;
3. call `canonicalize_tag_root`;
4. validate the resulting path;
5. count the rewrite in `_metrics`.

Add this metric when nonzero:

```json
{"canonical_root_rewrites": 1}
```

Do not change candidate coverage or category injection behavior.

Count one root rewrite per normalized model-emitted mapping before any later
group merge; do not count an already canonical path and do not count a failed
response. Validate the entire response before exposing a partially normalized
result or metrics. Tests must use multiple mappings that canonicalize to the
same path and assert exact candidate ordering and exact rewrite counts.

### Cache-stable Pass-3 normalization

`IngestionStageRunner` stores validator-normalized JSON and validates it again
on a cache hit. Therefore the validator must not derive rewrite metrics only
from the already canonical cached `tag`, or a live request and its cache hit
will report different metrics. Normalize every Pass-3 entry to include:

```json
{
  "candidate_id": "u1",
  "category": "when",
  "tag": "temporal/yesterday",
  "normalization": {
    "original_tag": "time/yesterday",
    "reserved_preference_prefix_recovered": false,
    "canonical_root_rewritten": true
  }
}
```

On a raw response, Python creates this object. On a canonical cached response,
validate the audit object, re-run transliteration, reserved-prefix recovery,
and root canonicalization from `original_tag`, and require the recomputed
result to equal the stored `tag` and flags. Recompute metrics from these
verified records. Never trust a model- or cache-supplied `_metrics` object. A
legacy cached mapping without this v2 normalization record is invalid under v2
and is deleted by the existing cache-hit validation flow.

### Pass 4

Apply the same canonical root normalization before final tag grouping. If two
groups become identical after safe root normalization, merge their candidate
IDs deterministically and preserve distinct category provenance.

Count rewrites in Pass-4 metrics as `canonical_root_rewrites`.

Canonicalize into a temporary result and finish all candidate-ID, path, and
decision checks before mutating or returning normalized mappings. When groups
merge, preserve candidate IDs by original proposed-candidate order rather than
model response order, preserve category first-occurrence order, and define the
rewrite metric per pre-merge model group. Reversed model group order must
produce the same normalized result and metrics.

Pass-4 root-rewrite metrics must be equally cache-stable. Each pre-merge
Pass-4 decision record retains its transliterated `original_tag`, canonical
`tag`, and `canonical_root_rewritten` boolean. Cached validation recomputes and
verifies those values rather than counting from the already canonical top-level
tag.

### Existing ontology comparison

When checking whether a final tag is an existing path, compare canonicalized
semantic paths. For a clean v2 run all newly created roots will already be
canonical. The canonicalized comparison is defensive and supports cached
within-v2 values; it must not be used as permission to resume a v1 corpus.

## Phase 4: Make the Pass-4 decision explicit

Change `PRUNING_PROMPT` output from:

```json
{
  "tag": "final/canonical_tag",
  "candidate_ids": ["candidate_id"]
}
```

to:

```json
{
  "tag": "final/canonical_tag",
  "candidate_ids": ["candidate_id"],
  "decision": "reuse",
  "compared_existing_tags": ["existing/path"],
  "reason": ""
}
```

Allowed decisions are exactly:

- `reuse`: the final tag is an existing canonical ontology path;
- `new`: no visible existing path preserves the complete meaning, so the final
  tag is new.

### Prompt rules

For `reuse`:

- `tag` must be one of the existing paths visible in the prompt after safe root
  canonicalization;
- `compared_existing_tags` must contain the reused tag and may list other
  visible alternatives;
- `reason` may be empty or a concise equivalence explanation.

For `new`:

- `tag` must not be an existing visible path;
- `compared_existing_tags` lists the closest visible alternatives, or is empty
  only when no plausible comparison was shown;
- `reason` is mandatory and must name the specific meaning that an existing
  alternative would lose;
- generic reasons such as “more specific,” “different,” or “new concept” are
  insufficient unless they identify the actual modifier, relation, quantity,
  condition, participant, or other distinction.

Add prompt examples for all of these cases:

1. reuse `activity/pottery_relaxing` for “pottery relaxation”;
2. reuse `temporal/yesterday` rather than create `time/yesterday`;
3. keep `activity/pottery_creative` separate from relaxation;
4. keep `activity/hiking_mountains` separate from `activity/hiking` when the
   mountain setting is explicitly meaningful;
5. never merge positive and negated constraints;
6. never merge differing quantities.

### Validator signature and behavior

Change the validator factory to receive the existing paths actually shown to
the model:

```python
validate_pruning_response_generator(
    proposed_mappings,
    *,
    visible_existing_tags,
    visible_likely_match_tags,
)
```

Pass `selection.paths` and the tags from `selection.likely_matches`; do not pass
the entire selection object into `validation.py` if that would create an import
cycle. `visible_likely_match_tags` must be an ordered subset of
`visible_existing_tags`. A `new` response may use an empty comparison list only
when this likely-match tuple is empty. A `reuse` response must include its final
tag in the comparison list regardless of whether that tag was classified as a
likely match.

The v2 raw response accepts only this top-level shape:

```json
{
  "mappings": [
    {
      "tag": "activity/pottery_relaxing",
      "candidate_ids": ["u1"],
      "decision": "reuse",
      "compared_existing_tags": ["activity/pottery_relaxing"],
      "reason": "same pottery relaxation concept"
    }
  ]
}
```

Do not retain the v1 object form `{tag: [ids]}`, scalar `candidate_ids`, a
stringified mappings value, missing decision fields, or alternate enum names.
Those shapes are validation failures under v2. The top-level `_metrics` key may
be present only on a canonical cached response and is always discarded and
recomputed; model-supplied metric values are never authoritative.

The validator must:

- retain exact candidate-ID coverage checks;
- retain deterministic categories from proposed mappings;
- reject unknown decisions;
- reject a `reuse` tag not present in `visible_existing_tags`;
- reject a `new` tag that is already visible as an existing tag;
- validate every `compared_existing_tags` entry and require it to be visible;
- reject missing/non-list comparison values;
- reject a new decision with a missing, blank, or generic reason;
- canonicalize safe root aliases before membership checks;
- retain decision metadata in normalized mappings rather than clearing it;
- merge duplicate final-tag groups only when their decision metadata is
  compatible; otherwise raise a structural response error;
- preserve deterministic output ordering based on the earliest candidate
  position.

Canonicalize and deduplicate `visible_existing_tags` once when constructing the
validator, preserving deterministic display order while using a set only for
membership. Canonicalize every compared path before membership checks, then
deduplicate `compared_existing_tags` without changing first occurrence. A
`new` proposal that canonicalizes to a visible existing path must be rejected,
even if the raw model strings differ.

Define compatible duplicate-group decisions narrowly. Two groups may merge
only when their canonical final tag and effective reuse/new status agree and
their audit fields can be combined without contradiction. For example, a
`reuse` and a `new` decision that normalize to the same existing path is an
error, not a merge. Perform all checks before returning any normalized output.

Use a deterministic minimum reason contract rather than attempting semantic
reason validation in Python: after trimming, a new-path reason must contain at
least three alphanumeric tokens and at least 12 characters, and its normalized
entire value must not be one of `different`, `more_specific`, `new_concept`,
`no_equivalent`, `not_equivalent`, or `none`. The focused LLM guard determines
whether the stated distinction is semantically valid.

Count reason tokens with `re.findall(r"[A-Za-z0-9]+", reason)`. Normalize the
whole value for the generic-reason denylist by case-folding, replacing every
non-alphanumeric run with one underscore, and stripping leading/trailing
underscores. A non-empty `reuse` reason is trimmed but is not subject to the
new-path minimum. Reject non-string reason values for both decisions rather
than coercing them.

The normalized mapping shape returned by Pass 4 is exactly:

```json
{
  "candidate_ids": ["u1"],
  "categories": ["what"],
  "tag": "activity/pottery_relaxing",
  "decision": "reuse",
  "compared_existing_tags": ["activity/pottery_relaxing"],
  "reason": "same pottery relaxation concept",
  "pass4_decisions": [
    {
      "candidate_ids": ["u1"],
      "original_tag": "activity/pottery_relaxing",
      "tag": "activity/pottery_relaxing",
      "canonical_root_rewritten": false,
      "decision": "reuse",
      "compared_existing_tags": ["activity/pottery_relaxing"],
      "reason": "same pottery relaxation concept"
    }
  ]
}
```

`pass4_decisions` is mandatory in canonical normalized/cache output and is
created by Python, not requested from the model. It preserves every pre-merge
group. Records are ordered by the earliest grounded candidate position in each
record. Their candidate-ID sets must be non-empty, disjoint, and together equal
the top-level `candidate_ids` exactly.

For duplicate canonical-tag groups:

- all records must have the same `decision`;
- for `reuse`, every record's canonical `tag` is that same visible existing
  path;
- for `new`, every record's canonical `tag` is the same non-existing path;
- top-level `compared_existing_tags` is the first-occurrence union of record
  values in record order;
- top-level `reason` is the first non-empty reason in record order (all full
  reasons remain in `pass4_decisions`);
- top-level candidate IDs and categories are recomputed from grounded input
  order, never copied from a model or trusted cache.

A canonical cached entry includes `categories` and `pass4_decisions`. On cache
validation, revalidate every decision record from `original_tag`, recompute all
top-level fields and metrics, and require any supplied top-level derived fields
to match. A canonical-looking but internally inconsistent cache entry is
deleted and regenerated through the ordinary stage-runner path.

### Exact validation transaction

The Pass-4 validator performs these steps in order against temporary objects:

1. validate and index grounded proposed mappings, rejecting duplicate/blank
   candidate IDs before reading model output;
2. canonicalize/deduplicate the visible ontology snapshot;
3. parse only the strict v2 list shape or the strict canonical cached shape;
4. validate every group field and exact candidate-ID ownership;
5. transliterate, recover a reserved preference prefix, canonicalize the root,
   validate the path, and normalize it in the existing order;
6. canonicalize and validate every compared existing path and membership;
7. validate decision-specific tag membership and the exact reason contract;
8. reject missing, duplicate, or unknown candidate IDs;
9. merge only compatible groups and construct ordered decision records;
10. compute metrics and invariants;
11. only then replace `data` with canonical mappings and `_metrics`.

Every failure through step 10 leaves caller-owned proposed mappings and visible
paths unchanged and exposes no partial canonical response.

### Metrics

The Pass-4 validator (before collision review) must emit:

```text
initial_reused_existing
initial_created_new
canonical_root_rewrites
```

Require:

```text
initial_reused_existing + initial_created_new == final_tags
```

Count groups/final tags, not candidate IDs, for these two metrics. Existing
`proposed`, `retained`, `final_tags`, and `merged` semantics remain unchanged.
After the collision guard, `prune_mappings` must additionally recompute final
`reused_existing` and `created_new` counts against the canonical current
ontology. The final invariant is also:

```text
reused_existing + created_new == final_tags
```

This distinction prevents the metrics from claiming a path remained new when
the collision guard ultimately reused an existing path.

All metric values must be non-negative integers. Assert exact values for empty,
all-reuse, all-new, mixed, alias-rewrite, and post-normalization merge cases.
Validation retries must not double-count a rejected attempt.

## Phase 5: Add a focused new-path collision guard

Implement the guard in a new module:

```text
src/methods/tag_graph/ingestion/collision_guard.py
```

Do not put another large prompt in `pruning.py`.

### Required collision-guard API

Export these exact names and signatures so the guard can be unit-tested
independently of the whole pipeline:

```python
COLLISION_BATCH_SIZE = 8
COLLISION_MAX_TOKENS = 1_536
COLLISION_ALTERNATIVE_LIMIT = 8

@dataclass(frozen=True)
class CollisionGuardResult:
    mappings: list[dict]
    cached: bool
    metrics: dict[str, int]

def apply_new_path_collision_guard(
    runner: IngestionStageRunner,
    *,
    mappings: Sequence[Mapping[str, object]],
    proposed_mappings: Sequence[Mapping[str, object]],
    current_tags: Sequence[str],
    context_log: str = "",
    log_fn: Callable[[str], None] = print,
) -> CollisionGuardResult: ...
```

`proposed_mappings` is the grounded Pass-3 enrichment and supplies the
candidate content/type/category for each candidate ID. Reject duplicate or
missing grounded candidate IDs before constructing any prompt. The function
returns newly constructed mappings and never mutates either input sequence or
nested mapping objects. If there is no work, return equivalent copied mappings,
`cached=True`, and all four collision metrics set to zero.

### When the guard runs

After Pass 4 validation and before `categorize_retained_mappings`, inspect each
normalized mapping whose decision is `new`.

For each new tag:

1. rank current ontology matches using:
   - candidate contents for its candidate IDs;
   - the proposed/final new path;
   - the same controlled comparison features;
2. exclude the new path itself;
3. if `is_suspicious_new_tag` is false, retain the new mapping without an API
   call;
4. if true, add it to one focused collision request.

Partition suspicious mappings deterministically into consecutive slices of
exactly eight, except the final remainder, and issue exactly one request per
non-empty slice. Use this request-label format:

```text
pass_4_collision_guard_batch_1_of_1
```

Use `stage="pruning"` so existing dashboard stage accounting and circuit-breaker
semantics remain intact. The distinct prompt/request label still provides a
separate cache entry.

Call the stage runner with `cache_stage="pruning_collision"`. The reporting
stage remains `pruning`, while the explicit cache stage prevents Pass-4 and
collision artifacts from sharing a namespace. Use `expected_keys="decisions"`,
`initial_temperature=0.0`, `use_cache=True`,
`soft_final_validation=False`, and the ordinary configured provider and
validation retry counts. Do not implement a second retry loop in the guard.

Set the collision batch size to 8 and maximum output tokens to 1,536 per batch.

Generate suspicious work items in final-mapping order and alternatives in
rank/tie-break order. Remove the proposed canonical path and duplicate
alternatives before thresholding and batching. If no alternative remains, the
mapping is not sent to the guard. Batch boundaries must be exactly 8, so tests
must cover 0, 1, 8, 9, and 16 suspicious mappings.

### Collision prompt input

Define the literal `COLLISION_PROMPT` template and its
`format_collision_prompt(...)` renderer in
`src/methods/tag_graph/ingestion/prompts.py`. The renderer accepts only the
already normalized batch payload described below and performs no ontology
selection or comparison scoring. `collision_guard.py` imports both symbols;
`manifest.py` imports only `COLLISION_PROMPT` to compute its hash. Do not copy
the template into `collision_guard.py` or `manifest.py`, and do not make either
module import the other. This ownership keeps the prompt hash and rendered
requests derived from the same literal without creating an import cycle.

The renderer signature is exactly:

```python
def format_collision_prompt(
    items: Sequence[Mapping[str, object]],
) -> str: ...
```

It rejects an empty batch before rendering. `collision_guard.py` enforces the
one-to-eight item batch bound before calling it; this avoids a reverse import
from `prompts.py` into the guard. The guard, not the formatter, owns
collision-ID allocation, alternative ranking, and field validation.

For every suspicious mapping include only:

- a stable `collision_id` generated by Python;
- candidate IDs and grounded candidate contents;
- candidate types and categories;
- the new tag;
- the Pass-4 new-path reason;
- the top bounded existing alternatives and match reasons.

Do not include complete conversation bodies or the entire ontology.

Candidate content must be limited to the candidate IDs assigned to that one
mapping. Do not include neighboring candidates, hidden ontology paths, cache
credentials, provider configuration, environment values, or exception text.
Prompt construction must not mutate candidate or mapping objects.

The serialized item shape is exactly:

```json
{
  "collision_id": "c1",
  "candidate_ids": ["u1"],
  "candidates": [
    {
      "candidate_id": "u1",
      "candidate_type": "attribute",
      "category": "what",
      "candidate_content": "pottery is calming"
    }
  ],
  "new_tag": "activity/pottery_calming",
  "pass4_reason": "calming wording was retained as a new path",
  "alternatives": [
    {
      "tag": "activity/pottery_relaxing",
      "score": 7500,
      "reasons": ["same_root", "family:relax", "token:pottery"]
    }
  ]
}
```

Candidate arrays follow the mapping's candidate-ID order. Alternative arrays
follow rank order and contain at most eight unique canonical paths. Serialize
the batch with `json.dumps(..., ensure_ascii=False, sort_keys=True)` while
preserving all list order. `collision_id` values are global within the turn
(`c1`, `c2`, ...) before batching, so the ninth item is `c9`, not a second
`c1`.

### Collision output schema

```json
{
  "decisions": [
    {
      "collision_id": "c1",
      "decision": "reuse_existing",
      "tag": "activity/pottery_relaxing",
      "reason": "both denote pottery as relaxing"
    }
  ]
}
```

Allowed decisions:

- `reuse_existing`:
  - `tag` must exactly select one supplied existing alternative after safe root
    canonicalization;
- `keep_new`:
  - `tag` must equal the supplied new tag;
  - `reason` must identify the preserved distinction.

No third option is allowed. The guard cannot invent a different new tag.

### Collision validator

Implement exact collision-ID coverage with the same strictness used for
candidate IDs:

- every expected collision ID exactly once;
- no unknown or duplicate IDs;
- valid decision enum;
- valid tag syntax;
- `reuse_existing` selects only a supplied alternative;
- `keep_new` returns the original new path;
- nonempty reason for both outcomes;
- safe root normalization applied before comparison;
- output reordered to input order.

Accept only an object with a `decisions` list; do not repair a dict keyed by
collision ID, a stringified list, scalar IDs, or alternate decision names.
Trim reason text. Require at least three alphanumeric tokens and 12 characters
for `keep_new`, using the same generic-reason denylist as Pass 4. For
`reuse_existing`, require at least one alphanumeric token and four characters.
The validator builds a complete ordered temporary decision list and commits it
only after exact ID coverage succeeds.

A malformed response must use the existing validation retry machinery. A
provider error must use the existing provider retry machinery. Do not silently
keep the new tag after the guard was triggered and failed.

Validate every decision in a batch before applying any decision from that
batch. If a later batch fails after retries, return no partially rewritten
turn result. Retried or cached requests must not increment successful outcome
metrics more than once.

### Applying guard results

After validation:

- replace final tags for `reuse_existing` decisions;
- keep tags for `keep_new` decisions;
- regroup mappings that now share one final tag;
- merge candidate IDs in original candidate order;
- union categories without duplicates in first-occurrence order;
- preserve preference candidate IDs so
  `retained_preference_tags` derives mirrors from the final canonical base tag;
- ensure `derive_turn_aliases` sees the final post-guard tag;
- rerun ordinary final tag validation through the existing pipeline path.

Retain audit fields on each normalized final mapping. `canonicalization` is
always a list, including when only one pre-guard group contributed:

```json
{
  "canonicalization": [
    {
      "candidate_ids": ["u1"],
      "pass4_decision": "new",
      "pass4_reason": "calming wording was retained as a new path",
      "collision_checked": true,
      "collision_outcome": "reuse_existing",
      "original_tag": "activity/pottery_calming",
      "final_tag": "activity/pottery_relaxing",
      "reason": "both denote pottery as relaxing",
      "alternatives": ["activity/pottery_relaxing"]
    }
  ]
}
```

Use these exact outcomes:

- ordinary Pass-4 `reuse`: `collision_checked=false`,
  `collision_outcome="not_applicable"`, and final tag equal to the reused tag;
- Pass-4 `new` below the threshold: `collision_checked=false`,
  `collision_outcome="not_triggered"`, and final tag equal to the new tag;
- checked `keep_new`: `collision_checked=true`,
  `collision_outcome="keep_new"`;
- checked `reuse_existing`: `collision_checked=true`,
  `collision_outcome="reuse_existing"`.

Every audit record includes its contributing candidate IDs, Pass-4 decision and
reason, original canonical Pass-4 tag, final post-guard tag, alternatives, and
the guard reason (empty only for the two unchecked outcomes). Top-level
`decision` is recomputed against the canonical ontology at turn start:
`reuse` when the final path already existed and `new` otherwise.

If multiple pre-guard groups merge onto one final path, retain an ordered audit
entry for every contributing group; do not overwrite earlier original tags,
reasons, or alternatives with the last decision. Define one stable serialized
shape for this multi-source audit trail and use it consistently in cached
responses, turn metrics, and tests.

### Collision metrics

Add to `PruningStageResult.metrics`:

```text
collision_candidates
collision_checks
collision_reused_existing
collision_kept_new
```

Interpretation:

- `collision_candidates`: suspicious final groups considered;
- `collision_checks`: groups actually sent to the focused guard;
- `collision_reused_existing`: checked groups changed to an existing path;
- `collision_kept_new`: checked groups retained as new.

The last two must sum to `collision_checks`.

`collision_candidates` and `collision_checks` count pre-merge final groups,
while `final_tags` counts post-guard groups. A group sent exactly once counts
once even if its request is retried. Assert the invariant after all batches are
validated and applied, not after each partial batch.

`CollisionGuardResult.cached` is true when there are no requests or every
collision batch was a cache hit. `PruningStageResult.cached` is
`pass4_result.cached and collision_result.cached`. A successfully cached early
batch may remain on disk if a later batch exhausts retries; this is allowed and
safe, but no partially rewritten mappings, turn metrics, note, or ontology
state may be returned or stored.

Because the expanded Pass-4 response carries decisions and reasons, update
`pruning_max_tokens` explicitly rather than waiting for production truncation:

```text
1–8 proposed mappings:    1,536 tokens
9–16 proposed mappings:   3,072 tokens
17 or more mappings:      6,144 tokens
```

### Exact `prune_mappings` orchestration

Refactor `prune_mappings` in this exact order:

1. Return the documented empty result without selecting or calling a model when
   `proposed_mappings` is empty.
2. Compute one `OntologyPromptSelection` from the grounded proposed mappings
   and current ontology.
3. Format Pass 4 from that selection.
4. Construct the Pass-4 validator from the same `selection.paths` and
   `selection.likely_matches` tags.
5. Run and parse Pass 4. Treat its canonical normalized mappings as immutable
   input to the next step.
6. Run `apply_new_path_collision_guard` with the canonical Pass-4 mappings,
   grounded proposed mappings, and the original current ontology.
7. Regroup the guard result, validate every final semantic tag with the existing
   final-tag validator, and recompute effective `reuse`/`new` values against a
   once-canonicalized snapshot of `current_tags`.
8. Compute the complete pruning metric dictionary and all invariants.
9. Call `categorize_retained_mappings` only on final post-guard mappings.
10. Return `PruningStageResult` with the combined cache status described above.

No formatter, validator, or guard may independently reselect ontology paths.
No preference mirror or alias is generated inside `prune_mappings`; the
pipeline continues doing that after the final mappings return, ensuring both
derive from post-guard paths.

## Phase 6: Propagate and aggregate observability

Update:

- `src/methods/tag_graph/ingestion/runtime.py`;
- `src/methods/tag_graph/ingestion/metrics.py`;
- any runtime/dashboard summaries that enumerate metric keys.

Add case/run aggregate keys:

```text
pass3_canonical_root_rewrites
pass4_final_tags
pass4_merged
pass4_reused_existing
pass4_created_new
pass4_initial_reused_existing
pass4_initial_created_new
pass4_canonical_root_rewrites
pass4_collision_candidates
pass4_collision_checks
pass4_collision_reused_existing
pass4_collision_kept_new
```

Do not omit a turn metric from aggregation merely because the original short
list did not name it. The complete final pruning metric dictionary is exactly:

```text
proposed
retained
discarded
final_tags
merged
initial_reused_existing
initial_created_new
canonical_root_rewrites
reused_existing
created_new
collision_candidates
collision_checks
collision_reused_existing
collision_kept_new
canonicalization_decisions
```

For a non-empty successful turn, require all numeric keys to be present as
plain non-negative integers (`type(value) is int`, not booleans). For an empty
Pass-4 skip, `FourPassIngestionPipeline` retains the existing empty pruning
metrics object `{}`; the case runner adds zero for every aggregate key without
fabricating a turn-level decision record.

Use this exact nested-to-case mapping:

| Turn metric | Case/run metric |
| --- | --- |
| `mapping.canonical_root_rewrites` | `pass3_canonical_root_rewrites` |
| `pruning.final_tags` | `pass4_final_tags` |
| `pruning.merged` | `pass4_merged` |
| `pruning.initial_reused_existing` | `pass4_initial_reused_existing` |
| `pruning.initial_created_new` | `pass4_initial_created_new` |
| `pruning.canonical_root_rewrites` | `pass4_canonical_root_rewrites` |
| `pruning.reused_existing` | `pass4_reused_existing` |
| `pruning.created_new` | `pass4_created_new` |
| `pruning.collision_candidates` | `pass4_collision_candidates` |
| `pruning.collision_checks` | `pass4_collision_checks` |
| `pruning.collision_reused_existing` | `pass4_collision_reused_existing` |
| `pruning.collision_kept_new` | `pass4_collision_kept_new` |

Retain all pre-existing metric keys and ordering in
`INGESTION_METRIC_KEYS`; append the new keys in the order shown above. Update
every exact-key characterization fixture instead of making tests compare only
a subset.

The turn-level nested pruning metrics must additionally retain a compact
`canonicalization_decisions` list for auditing. Aggregate only numeric counts;
do not concatenate all decision text into run-level dashboard state.

Build `canonicalization_decisions` by flattening final mappings in final
mapping order and each mapping's audit records in record order. Each compact
record contains only:

```json
{
  "candidate_ids": ["u1"],
  "pass4_decision": "new",
  "collision_checked": true,
  "collision_outcome": "reuse_existing",
  "original_tag": "activity/pottery_calming",
  "final_tag": "activity/pottery_relaxing",
  "alternatives": ["activity/pottery_relaxing"],
  "pass4_reason": "calming wording was retained as a new path",
  "reason": "both denote pottery as relaxing"
}
```

Do not include candidate content, evidence, conversation text, prompts, cache
paths, provider errors, environment variables, or credentials. This list may
be retained in turn/case audit artifacts but is excluded from numeric run
aggregation, dashboard summaries, and hourly email bodies.

Do not place source dialogue or API secrets in metrics.

The later evaluation script must expose these derived reporting fields:

```text
existing_reuse_rate = reused_existing / final_tags
new_paths_per_100_candidates = 100 * created_new / pass4_retained
collision_reuse_rate = collision_reused_existing / collision_checks
```

Handle zero denominators explicitly.

The exact zero-denominator representation is `None` in Python and `null` in
JSON; human-readable reports render it as `n/a`. Do not report `0.0`, because
zero successful checks and a zero reuse rate are different observations.

Numeric aggregation must sum each completed turn exactly once across retries,
resume, and cached execution. Missing v2 keys in a genuinely empty v2 turn use
zero; missing keys in a v1 artifact are not silently reinterpreted as observed
v2 decisions. Derived rates must return the repository's documented zero-case
representation and never `NaN` or infinity. Dashboard and hourly email output
may show numeric summaries, but must not embed candidate contents, decision
reasons, source dialogue, or credentials.

### Durable v2 decision audit

The existing benchmark result objects are in-memory, while the quality script
runs later from the data directory. Prompt caches store responses but not the
rendered prompt context, so they are not a sufficient or unambiguous source for
post-collision audit metrics. Persist one deterministic audit sidecar per v2
interaction. Implement all sidecar path construction, validation, atomic
writing, and loading in the new module
`src/methods/tag_graph/ingestion/decision_audit.py`; do not duplicate its JSON
contract in benchmark-specific runtimes or the quality-analysis module.

Export this exact API:

```python
AUDIT_SCHEMA_VERSION = "canonical_reuse_audit_v1"

class DecisionAuditError(ValueError): ...

def decision_audit_path(case_dir: Path, interaction_id: str) -> Path: ...

def build_decision_audit(
    *,
    benchmark: str,
    case_id: str,
    interaction_id: str,
    note_prefix: str,
    memory_worthy: bool,
    stage_status: Mapping[str, str],
    metrics: Mapping[str, object],
) -> dict[str, object]: ...

def write_decision_audit_atomic(
    case_dir: Path,
    audit: Mapping[str, object],
) -> Path: ...

def load_decision_audit(
    path: Path,
    *,
    expected_benchmark: str,
    expected_case_id: str,
    expected_interaction_id: str,
    expected_note_prefix: str,
) -> dict[str, object]: ...
```

`build_decision_audit` validates and returns a newly allocated canonical
dictionary. `write_decision_audit_atomic` revalidates before serialization,
writes UTF-8 JSON using `ensure_ascii=False`, `sort_keys=True`,
`separators=(",", ":")`, and one trailing newline, then replaces the final
path. `load_decision_audit` rejects a non-object, unknown/missing top-level
keys, the wrong schema/pipeline/identity/prefix, invalid status values, and an
invalid nested v2 metric contract. No function mutates caller-owned mappings.

Use this path:

```text
<case_dir>/.ingestion_audit/<sha256(interaction_id)[:16]>.json
```

Use this exact schema:

```json
{
  "schema_version": "canonical_reuse_audit_v1",
  "pipeline_version": "four_pass_hierarchical_v2",
  "benchmark": "locomo",
  "case_id": "conv-1",
  "interaction_id": "turn-3",
  "note_prefix": "2023-01-03-001-",
  "memory_worthy": true,
  "stage_status": {
    "user_concepts": "LIVE",
    "assistant_concepts": "cache",
    "mapping": "LIVE",
    "pruning": "cache"
  },
  "metrics": {
    "mapping": {},
    "pruning": {}
  }
}
```

The top-level key set and four `stage_status` keys are exact. The nested metric
dictionaries are the validated turn metrics described above, including
canonicalization decisions but excluding extraction diagnostics and
candidate/source content. `metrics` contains exactly `mapping` and `pruning`.
When a pipeline stage was skipped and its metric dictionary is absent,
`build_decision_audit` emits `{}` for that stage; it does not synthesize
numeric decision observations.
Preserve the existing stage-status spelling used by `TurnIngestionResult`;
accepted serialized values are exactly `"LIVE"`, `"cache"`, and `"skip"`.
Centralize that tuple next to the audit validator or add a parity test against
pipeline construction; do not accept case variants or invent a sidecar-only
status.

In `FourPassCaseRunner.ingest_case`, compute `note_prefix` with the
existing `format_note_prefix`, call `build_decision_audit`, and atomically write
the sidecar after the pipeline and candidate-free storage policy return
successfully but before `store.remember_turn` mutates the note and ontology. If
note storage subsequently fails, an orphan sidecar is harmless and is
overwritten on retry; evaluators include it only when exactly one note resolves
from its `note_prefix`. Zero or multiple matching notes is an integrity error
for a completed v2 interaction. If sidecar writing fails, fail the interaction
before writing the note.

Pass `build_decision_audit` a new two-key metrics dictionary constructed as
`{"mapping": dict(turn_result.metrics.get("mapping", {})), "pruning":
dict(turn_result.metrics.get("pruning", {}))}`. Do not pass extraction
diagnostics or retain references to the mutable turn-result dictionaries.

On a v2 resume, when `find_existing_note` returns a note, call
`load_decision_audit` before incrementing processed/skipped counters or
notifying progress completion. The sidecar identity and `note_prefix` must
match that note and interaction; a missing or inconsistent sidecar is a
resume-integrity error rather than an instruction to fabricate zero metrics.
Populate the skipped interaction's stage status and metrics from the validated
sidecar so resumed case/run metrics equal a clean uninterrupted run.

`FourPassCaseRunner` is the four-pass runner and always writes/requires
this v2 audit; it imports `FOUR_PASS_PIPELINE_VERSION` rather than accepting a
runtime bypass flag. Production manifest preflight rejects v1 before this
runner is constructed. The historical-v1 exemption applies only to offline
quality analysis of existing corpora, not to runtime resume. Update runner
fixtures that synthesize an existing v2 note to synthesize its matching audit
as well; do not weaken the production default for test convenience.

Never put user/assistant text, candidate content/evidence, prompts, API keys,
environment variables, provider error bodies, or email addresses in the
sidecar. Add tests for atomic replacement, orphan exclusion, missing-v2-audit
resume rejection, confirmation that v1 is rejected during manifest preflight
before audit lookup, and deterministic byte-equivalent output for a live run
versus cache replay.

## Phase 7: Versioning, cache, and resume safety

### Centralize the pipeline version

Define `FOUR_PASS_PIPELINE_VERSION` in exactly
`src/methods/tag_graph/ingestion/contracts.py`. This module contains constants
and dependency-light contracts only and must not import pipeline, runtime,
prompt, validation, mapping, pruning, or evaluation modules.

The constant is exactly:

```python
FOUR_PASS_PIPELINE_VERSION = "four_pass_hierarchical_v2"
```

Do not expose a caller-overridable default that still spells v1. Functions may
accept an explicit pipeline version for tests or non-four-pass modes, but every
four-pass default and runtime call must import this constant.

Use it in:

- `src/evaluations/locomo_runtime.py`;
- `src/evaluations/atant_runtime.py`;
- `src/evaluations/longmemeval_runtime.py`;
- `src/evaluations/ingestion/pipeline_factory.py`;
- `src/methods/tag_graph/ingestion/manifest.py` defaults;
- tests and fixtures that assert the version.

Replace semantic hardcoded literals rather than introducing another duplicate.

Run this repository audit and classify every match before finishing Phase 7:

```bash
rg -n 'four_pass_hierarchical_v1|four_pass_hierarchical_v2' src tests
```

Expected v1 occurrences after migration are limited to negative-test fixtures,
historical compatibility documentation, and explicit rejected-manifest data.
No production default, runtime factory, manifest writer, or resume validator may
retain a v1 literal.

### Resume policy

Required behavior:

- v2 case into a v2 run with identical current prompt hashes: resume allowed;
- v1 case into a v2 run: resume rejected with a clear pipeline-version error;
- v2 case with unknown prompt hashes: resume rejected;
- current extraction/mapping/pruning prompt changes are represented by fresh
  prompt hashes;
- do not add the immediately previous prompt hash bundle to
  `compatible_extraction_prompt_hashes` for this semantic migration.

Perform version and prompt-hash compatibility checks before loading a cached
case into mutable run state or writing any output. A rejected resume must leave
notes, ontology, manifest, progress state, and metrics unchanged. Test both a
single-case run and a multi-case run in which one incompatible case is
encountered.

All benchmark runtimes must preflight every selected case with an existing
manifest before processing the first case or starting worker mutation. Compute
the desired manifest/config fingerprint in memory, read and validate existing
manifests, and only after all selected cases pass may workers create stores,
  pipelines, progress files, notes, or ontology changes. Do not create case
  output directories during preflight. This all-cases preflight prevents a multi-case run
from updating early cases before discovering a later incompatible case.

### Prompt cache behavior

Changed Pass-3/Pass-4 prompt text naturally changes prompt-keyed cache entries.
The collision guard uses its own prompt and therefore its own cache entry.

Extend `extraction_prompt_hashes()` without renaming the compatibility API. Its
v2 dictionary contains exactly the existing `user`, `assistant`, `mapping`, and
`pruning` keys plus:

```text
collision
```

Hash `prompts.COLLISION_PROMPT`, not a rendered request. Manifest equality is
exact-key equality: a v2 manifest missing `collision`, containing an unknown
extra prompt key, or carrying a different collision hash is rejected.
Do not add any v2 hash bundle to the historical v1 compatibility tuple during
this migration.

Verify with tests that:

- a cached Pass-4 response goes through the new validator and retains decision
  metadata;
- malformed old Pass-4 response shape is not treated as a valid v2 response;
- collision decisions are cacheable and a resumed within-v2 request avoids an
  extra provider call;
- no v1 case-level resume can create a mixed old/new ontology.

The collision-guard cache identity must include every input that can change its
decision: pipeline version, prompt text/hash, provider and model identity under
the existing cache policy, canonical proposed tag, Pass-4 reason, grounded
candidate contents, and the ordered alternatives/reasons. Changing the current
ontology or any supplied alternative must not reuse a stale collision result.

The existing `CasePromptCache` already hashes provider, model, pipeline version,
cache stage, rendering mode, and the complete rendered prompt. Preserve that
mechanism; do not invent a parallel cache-key builder. Tests must prove that the
path changes independently when each of these changes: proposed tag, Pass-4
reason, one candidate content string, one alternative tag, one alternative
score/reason, model, pipeline version, or `cache_stage`. Reordering an input
list is also a cache-key change because list order is decision context.

## Phase 8: Test plan

Add all tests below. Reuse existing test helpers and scripted clients; no test
may call an external model or network service.

### A. `tests/methods/tag_graph/ingestion/test_canonical_reuse.py`

Create a dedicated unit-test module covering:

1. `time/yesterday -> temporal/yesterday` and `changed=True`.
2. `temporal/yesterday` unchanged.
3. Only the root is rewritten.
4. `activity/time_management` unchanged.
5. Empty/malformed paths are not repaired into valid paths.
6. Preference mirrors and alias entries are excluded from semantic matching.
7. Comparison tokens unify:
   - relax/relaxing/relaxation/calming;
   - forest/forests;
   - make/made/making.
8. Comparison tokens retain distinct:
   - creative versus relaxing;
   - positive versus negated;
   - quantities 3 versus 4;
   - hiking versus hiking mountains.
9. Ranking is deterministic across repeated calls and shuffled input tags.
10. Exact normalized path ranks above family/partial matches.
11. Strong observed pairs appear inside the requested limit.
12. Weak unrelated tags are excluded or ranked below strong matches.
13. `is_suspicious_new_tag` is true for the observed defect pairs.
14. It is false when there is no meaningful nearby existing path.
15. Actually malformed alias-root paths remain byte-for-byte unchanged, and a
    valid root-only tag is not mislabeled malformed.
16. True Unicode case-folding and ASCII/Unicode punctuation splitting work.
17. `houses`, `cases`, `boxes`, and `berries` receive only the intended
    conservative comparison form, without `hous`, `cas`, or `boxe` fragments.
18. The actual first component and every legal generic concept root are barred
    from satisfying the additional-token condition.
19. A family word or its generated singular form cannot count as both the
    family match and the additional token.
20. Every score band is tested at its exact value, and weak overlap remains at
    most `3_999` even with eight or more shared words.
21. Limits `-1`, `0`, `1`, and values above the match count have defined bounded
    results.
22. Root aliases that collapse duplicate current paths return one deterministic
    canonical match.
23. The input tag sequence and relevance/proposed strings are not mutated.
24. Score, path order, and complete reason tuples are invariant under shuffled
    inputs.
25. Syntax behavior remains in parity with the production tag validator.
26. Direct parent/child paths score exactly `4_000` even when their raw
    non-root Jaccard would otherwise meet the `6_500` threshold.
27. Every entry in the plural exception map returns exactly the original token
    plus its one mapped form, and every invariant word returns only itself.
28. No token produces more than one derived surface-form guess; controlled
    family keys do not count as surface guesses.
29. The accepted morphology-policy constants are not expanded for arbitrary
    dictionary examples absent corpus evidence.
30. The minimum Pass-3 comparisons work with `proposed_tag=None`, not only when
    a proposed path is supplied.

### B. Extend `tests/methods/tag_graph/ingestion/test_prompts.py`

Cover:

1. Pass 3 includes likely equivalents with reason labels.
2. Pass 4 includes likely equivalents with reason labels.
3. Pottery relaxation retrieves calming/relaxing/relaxation variants.
4. Forest singular/plural variants are both discoverable.
5. `time/yesterday` finds `temporal/yesterday`.
6. Preference mirror and `alias:` paths remain excluded.
7. Total candidate limits and child limits are still honored.
8. Ancestors remain present for selected deep paths.
9. The exact existing proposed tag wins priority under tight limits.
10. Prompt contains the new Pass-4 decision schema and all required semantic
    preservation warnings.
11. Prompt formatting does not mutate input candidates or tag lists.
12. `filter_ontology_for_ingestion` and `filter_ontology_for_pruning` return
    the exact `list(selection.paths)` values from their phase-specific selector.
13. The likely-match subsection and broader ontology together contain no more
    than the configured unique visible-path limit.
14. Exact and strong matches survive capacity pressure and sibling expansion.
15. Paths selected by multiple mechanisms appear only once.
16. The exact visible-path tuple rendered in the prompt is the tuple supplied
    to validation; no helper performs a second selection.
17. Limits at 0, 1, capacity minus one, capacity, and capacity plus one preserve
    the documented priority policy.
18. Negated, quantified, and parent/child alternatives are described as
    comparisons rather than asserted equivalents.
19. Complete path and reason ordering is stable under shuffled ontology input.
20. Pass-3 selection calls semantic ranking once; Pass-4 selection calls it
    once per proposed mapping and resolves duplicate matches by maximum score,
    then earliest proposed position.
21. A deep exact target survives `limit=1` without its ancestors; increasing
    capacity adds ancestors without evicting the target.
22. Child expansion happens only after exact, strong, and ancestor allocation,
    and each parent observes its exact child bound.
23. `likely_matches` is an ordered subset of unique `paths`; every likely path
    is visible and no hidden path appears in a reason section.
24. The Pass-4 compact input includes grounded candidate content but excludes
    full dialogue, evidence not selected as content, and model-authoritative
    categories.
25. Compatibility facades return `list(selection.paths)` exactly.
26. A 100-shuffle fixture with equal scores, duplicate root aliases,
    intermediary nodes, and preference/alias noise is byte-stable.

### C. Extend `tests/methods/tag_graph/ingestion/test_validation.py`

Pass 3 tests:

1. Root alias is rewritten and counted.
2. Non-root `time` token is unchanged.
3. Exact candidate-ID coverage remains mandatory.
4. Preference-prefix recovery still happens before root normalization.
5. Live normalization stores verified original-tag/normalization provenance.
6. Revalidating canonical cached output preserves the exact live metrics.
7. A v1 cached mapping without v2 normalization provenance is rejected.
8. A forged/inconsistent normalization record is rejected.
9. A late invalid mapping commits no partial normalized data or `_metrics`.
10. Multiple mapping batches aggregate exact rewrite counts once each.

Pass 4 tests:

1. Valid `reuse` of a visible existing path.
2. Valid `new` with a specific reason.
3. Unknown decision rejected.
4. Reuse of a non-visible/non-existing path rejected.
5. New decision pointing to a visible existing path rejected.
6. Compared path not shown to model rejected.
7. Missing/non-list `compared_existing_tags` rejected.
8. Blank/generic new reason rejected.
9. Root alias rewrite happens before membership comparison.
10. Root rewrite can merge two final groups without losing IDs/categories.
11. Duplicate or missing candidate IDs remain rejected.
12. Decision/audit metadata survives normalized output.
13. Metrics satisfy reuse/new and merge invariants.
14. Cross-category provenance remains allowed and exact duplicate category/tag
    pairs remain eliminated downstream.
15. Placeholder and malformed final tags remain rejected.
16. Reversed model group order produces identical normalized mappings and
    metrics.
17. A failed late validation check exposes no partial normalized result and no
    rewrite metrics.
18. Rewrite counts are exact before merges and validation retries do not count
    rejected attempts.
19. Canonicalized compared paths are deduplicated in first-occurrence order.
20. A raw `new` path that canonicalizes to a visible existing path is rejected.
21. Conflicting reuse/new metadata for groups that normalize to one tag is
    rejected rather than silently merged.
22. Visible ontology and response inputs remain unchanged after success and
    failure.
23. The v1 dict response shape, stringified mappings, scalar candidate IDs,
    and missing decision metadata are rejected under v2.
24. A non-empty likely-match set requires a `new` decision to compare at least
    one visible tag; an empty likely set permits an empty comparison list.
25. Reuse comparison lists must include the reused final tag.
26. Reason tokenization, length boundary (11 versus 12 characters), token-count
    boundary (2 versus 3), punctuation normalization, and generic denylist are
    exact.
27. Merged compatible groups produce the exact top-level first-reason and
    first-occurrence comparison union plus one ordered decision record per raw
    group.
28. Cached canonical Pass-4 output revalidates to a byte-equivalent normalized
    object and identical metrics.
29. Missing, overlapping, reordered, or inconsistent cached decision records
    are rejected.
30. Model/cache `_metrics` values are ignored and deterministically recomputed.

### D. Add `tests/methods/tag_graph/ingestion/test_collision_guard.py`

Cover:

1. No suspicious new tags means no LLM call.
2. Multiple suspicious mappings are batched deterministically.
3. Batches larger than eight split predictably.
4. `reuse_existing` rewrites to a supplied alternative.
5. `keep_new` preserves the exact new path.
6. Unknown/duplicate/missing collision IDs are rejected.
7. Reuse target outside supplied alternatives is rejected.
8. Keep-new output with a changed tag is rejected.
9. Empty reason is rejected.
10. Root aliases are normalized before comparison.
11. Rewritten groups sharing one tag merge candidate IDs in input order.
12. Categories union without duplicates and preserve first occurrence.
13. Negation test retains separate tags.
14. Quantity test retains separate tags.
15. `pottery_creative` versus `pottery_relaxing` remains separate.
16. `hiking_mountains` versus `hiking` can remain separate with a meaningful
    reason.
17. Pottery calming/relaxing can reuse one existing path.
18. Forest singular/plural can reuse one existing path.
19. Provider retry and validation retry behavior use existing runner policies.
20. Cached valid decision avoids another scripted provider call.
21. A triggered but exhausted guard raises rather than silently accepting new.
22. No diagnostic contains unneeded source dialogue or secrets.
23. Batch boundaries for 0, 1, 8, 9, and 16 suspicious groups are exact.
24. Proposed-path and duplicate alternatives are removed before thresholding;
    an empty alternative set makes no call.
25. A malformed decision late in a batch applies none of that batch.
26. Failure of a later batch returns no partially rewritten turn result.
27. Retries and cache hits count each checked group and outcome exactly once.
28. Only candidate contents belonging to the mapped candidate IDs enter the
    collision prompt.
29. Multiple groups converging on one tag retain every ordered audit entry.
30. Prompt construction and guard application do not mutate their inputs.
31. Collision IDs remain global across batches (`c8`, then `c9`) and response
    order is normalized back to that input order.
32. The stage-runner call uses `stage="pruning"` and
    `cache_stage="pruning_collision"` with the exact request label and token
    limit.
33. The prompt JSON has the exact bounded input shape and deterministic key/list
    ordering.
34. Keep-new reason boundaries and reuse-existing reason boundaries are exact.
35. No-work returns copied equivalent mappings, `cached=True`, and an exact
    four-key zero metric dictionary.
36. Mixed live/cache collision batches compute `cached=False`; all cached or no
    batches compute `cached=True`.
37. An early successful batch cache may remain after later failure, but no
    mapping/metric result or persistent note/ontology mutation escapes.
38. Every unchecked and checked outcome produces the exact canonicalization
    audit enum and required fields.
39. Proposed mappings with duplicate/missing grounded candidate IDs fail before
    a prompt or provider call.

### E. Extend `tests/methods/tag_graph/ingestion/test_pruning.py`

Update old response fixtures to the new Pass-4 schema. Test:

1. normalized mapping retains decision metadata;
2. result tags use post-collision paths;
3. result metrics contain all new counts;
4. output token allowance remains adequate after schema growth; increase it if
   tests demonstrate truncation risk rather than keeping the old allowance
   blindly;
5. empty proposed mappings still skip every call;
6. compatibility wrapper still returns final tags;
7. preference candidates mirror the post-collision canonical base tag.
8. selection is computed once and the identical visible snapshot reaches
   formatter and validator;
9. collision guard runs after canonical Pass-4 validation and before
   categorization;
10. final `reuse`/`new` values are recomputed against canonical turn-start
    ontology paths;
11. final mappings validate before tags are categorized;
12. combined cache status follows the exact Boolean truth table;
13. exact metric dictionaries satisfy every initial/final/collision invariant;
14. multi-group convergence preserves candidate order, category order, and all
    audit records;
15. failure after Pass 4 but during collision review returns no partial
    `PruningStageResult`;
16. Pass-4 token limits are exactly 1,536 at 0/1/8, 3,072 at 9/16, and 6,144 at
    17 and above (the empty path still skips the call).

### F. Extend `tests/methods/tag_graph/ingestion/test_mapping.py`

Test:

1. root normalization metric aggregation across mapping batches;
2. current candidate batching/order is unchanged;
3. better ontology selection is used for every batch;
4. no candidate is lost;
5. existing category authority remains deterministic.
6. cached and live batches retain byte-equivalent normalization records and
   exact root-rewrite metrics;
7. `_add_mapping_metrics` aggregates root rewrites and preserves existing lost
   candidate detail ordering;
8. failure in a later mapping batch returns no successful stage result and does
   not mutate earlier batch input;
9. formatting receives one precomputed selection per batch and never reselects.

### G. Extend `tests/methods/tag_graph/ingestion/test_pipeline.py`

Test a complete mocked turn where:

1. Pass 3 proposes `activity/pottery_calming`;
2. Pass 4 marks it new;
3. collision guard reuses `activity/pottery_relaxing`;
4. final `what` tag is only `activity/pottery_relaxing`;
5. mapping provenance retains every candidate ID;
6. preference mirror, if applicable, becomes
   `preference/activity/pottery_relaxing`;
7. aliases attach to the final canonical path;
8. metrics record the collision reuse;
9. no pre-collision tag reaches the final note response.

Assert the exact final mapping objects and exact metric dictionary, not only
individual tag membership. Repeat with reversed scripted response group order
and confirm byte-equivalent normalized output.

Also test a negative complete turn where mountain hiking remains separate from
general hiking.

Add complete-turn cases for: exact temporal root reuse without collision call;
an unchecked genuinely new tag; a checked keep-new negation/quantity tag; two
new groups converging on one existing tag; cache-hit replay with identical
metrics/audit; and collision exhaustion with no note-ready result. Assert
preference mirrors, aliases, structured-preservation auditing, stage status,
and `has_memory_worthy_content` retain their pre-change semantics.

### H. Version and metric tests

Update/add tests in:

- `tests/evaluations/ingestion/test_prompt_manifest_regression.py`;
- `tests/evaluations/ingestion/test_decision_audit.py` (new durable-sidecar
  contract tests);
- `tests/evaluations/benchmarking/test_metrics_aggregation.py`;
- `tests/evaluations/benchmarking/test_ingestion_runner.py`;
- `tests/evaluations/test_ingestion_canonical_reuse_quality.py` (new pure
  analysis-contract tests);
- runtime characterization tests that enumerate exact metrics;
- benchmark golden/system tests affected by Pass-4 fixture shape.

Cover v1 rejection, v2 resume, numeric aggregation, zero/default behavior, and
case/run propagation of all new metrics.

Also cover rejection before any output mutation, no retry/cache double-count,
collision-cache invalidation when alternatives or grounded contents change,
and the documented zero-denominator representation without `NaN` or infinity.

The decision-audit suite must additionally assert the exact SHA-256 path,
exact top-level/nested key sets, exact UTF-8 serialized bytes, all three status
values and rejection of variants, normalization of absent empty-stage metrics
to `{}`, rejection of unknown keys and wrong identities, same-directory atomic
replacement, no leftover temporary file after success, preservation of an
existing valid file when serialization/replace is forced to fail, note-prefix
join cardinality, and no mutation of caller data. Runner tests must compare a
clean uninterrupted case with a partially resumed case and require identical
case metrics and interaction audit data.

The version/cache suite must additionally assert:

- every production four-pass runtime/factory/default imports the one v2
  constant;
- `extraction_prompt_hashes()` has exactly five keys, including `collision`;
- a missing/extra/different collision hash rejects resume;
- v1 appears only in explicit negative fixtures after an `rg` audit;
- all selected existing case manifests are preflighted before the first case
  mutates output;
- cache paths change independently for provider, model, pipeline version,
  rendering mode, cache stage, proposed tag, reason, candidate content, and
  ordered alternatives;
- canonical cached Pass-3, Pass-4, and collision responses yield the same
  normalized objects and metrics as their original live responses;
- old response shapes are deleted on cache validation failure and cause one
  live regeneration through existing retry policy.

### I. End-to-end regression fixture

Add a small synthetic four-pass system fixture with sequential turns sharing
one case ontology:

1. First turn establishes `activity/pottery_relaxing`.
2. Second turn describes pottery as calming and reuses the first path.
3. Third turn describes pottery as creative and creates/retains a separate
   `activity/pottery_creative` path.
4. Fourth turn creates `temporal/yesterday` from a model proposal of
   `time/yesterday` through deterministic root normalization.
5. Fifth turn includes a negated or quantified near-match and proves no unsafe
   merge occurs.

Assertions:

- ontology contains one pottery-relaxation canonical node;
- both relaxation notes use it;
- creativity remains separate;
- only `temporal/yesterday` exists, not `time/yesterday`;
- all expected notes are written;
- ontology reload resolves every final tag;
- no candidate ID is lost;
- reuse/new/collision metrics match exact expected values;
- rerunning with the same v2 cache creates no unexpected live calls.

Give every scripted response in this fixture its exact expected request label,
cache stage, and call count. Assert the complete ontology node set, complete
note tag dictionaries, complete normalized mappings/audit records, and complete
numeric metric dictionary after every turn—not only the final aggregate. Then
rerun the entire fixture from cache and compare those artifacts byte-for-byte,
excluding only inherently variable filesystem timestamps if any.

## Phase 9: Evaluation support

Create `src/evaluations/ingestion_canonical_reuse_quality.py` and call it from
the existing `src/evaluations/ingestion_quality.py` CLI. It must compute, per
model and overall:

- unique final tags;
- singleton tag count/rate;
- assignments per unique tag;
- reused-existing count/rate from v2 metrics when available;
- new paths per 100 retained candidates;
- canonical root violations (`time/...` when `temporal/...` is canonical);
- likely near-duplicate pairs using comparison features;
- collision checks and outcomes;
- a sample of retained-new reasons;
- a sample of collision reuses.

The new module is a focused pure helper rather than another branch in the
current note-grounding analysis. Its public analysis function accepts already
loaded case records/metrics in tests and filesystem roots only in a thin
adapter. It never writes unless the caller explicitly invokes the existing
output writer.

The filesystem adapter reads v2 decision data only from validated
`.ingestion_audit/*.json` sidecars and joins them to actual notes within the
manifest case directory using the validated `note_prefix`; the benchmark,
case, and interaction IDs remain the identity keys for deduplication and error
reporting. Do not scan arbitrary prompt-cache responses and do not infer
collision context from cache filenames. Ignore orphan sidecars without an
actual note but report their count as an integrity warning; zero notes for an
orphan is allowed, more than one matching note is an integrity error, and a
completed v2 note missing its required sidecar is a strict-mode error.

Use these exact definitions, separately within each case ontology before
aggregating:

- semantic assignment: one `(note, category, base_tag)` occurrence after
  excluding `NA`, `preference/...` mirrors, and alias metadata;
- unique final tags: number of distinct base tags with at least one semantic
  assignment;
- singleton tags: distinct base tags with exactly one assignment;
- singleton rate: singleton tags divided by unique final tags;
- assignments per unique tag: total semantic assignments divided by unique
  final tags;
- reused/new/collision counts: v2 aggregate metric values, never reconstructed
  from tag spelling;
- reuse rate: summed `reused_existing / final_tags`;
- new paths per 100 retained candidates: `100 * created_new / pass4_retained`;
- canonical-root violations: assignments and distinct paths whose first
  component is a key in `CANONICAL_ROOT_ALIASES` instead of its mapped value;
- likely near-duplicate pair: an unordered pair of distinct canonical base
  paths from the same case whose comparison rank is at least `6_000`, after the
  exclusions below. Emit each pair once as `(min_path, max_path)` with score and
  reasons.

Overall rates are recomputed from summed numerators and denominators; never
average per-model percentages. Undefined denominators use `None`/JSON `null`.
Percent fields are explicitly suffixed `_pct` and use `100 * ratio`; rate fields
without `_pct` remain in `[0, 1]`.

Do not retroactively infer v2 decision metrics for historical v1 corpora.
Report them as unavailable for v1.

Determine availability from the validated manifest pipeline version and the
presence of a complete v2 metric/audit contract. For v1, set all v2-only counts,
rates, and samples to `None` and include
`"v2_decision_metrics_available": false`. For v2, missing required numeric
keys, violated sum invariants, negative/non-integer values, or missing audit
records when samples are requested are data-integrity errors. The library
raises a typed analysis error in strict mode; the CLI reports the case/model
path and exits nonzero. Do not silently replace malformed v2 data with zeros.

For likely near-duplicate reporting, label the result as a review queue, not a
proven error count. Exclude:

- exact identical paths;
- generated preference mirrors;
- alias metadata;
- parent/child pairs unless their terminal semantics are also suspiciously
  close.

Also exclude pairs that differ in an explicit negation token or explicit
numeric token. They may still appear in collision audit statistics, but the
offline near-duplicate queue must not present them as likely errors. Do not
compare tags across different case ontologies.

Sort the review queue by model, case ID, score descending, left path, then right
path. Sort retained-new and collision-reuse samples by model, case ID, final
tag, original tag, then candidate-ID tuple. Take the first 20 after sorting;
make the sample limit an explicit argument defaulting to 20.

Add unit tests with a tiny synthetic ontology for all evaluation metrics.

Evaluation output must be deterministic for identical input. Sort review pairs
and samples by an explicit stable key; do not depend on filesystem traversal,
dictionary insertion from parsed artifacts, or set order. Tests must cover an
empty corpus, a v1 corpus, a complete v2 corpus, missing optional audit text,
zero denominators, and malformed/internally inconsistent v2 metrics. Reject or
surface inconsistent v2 invariants rather than quietly publishing misleading
rates. Cross-check aggregate counts against the underlying turn metrics and do
not mutate or rewrite evaluated data.

## Phase 10: Documentation updates

After implementation, update:

- `docs/tag_ingestion_quality_assessment.md`:
  - mark item 3 implemented for future runs;
  - describe deterministic root normalization, comparison selection, explicit
    decisions, collision guard, metrics, and clean-rerun requirement;
- `docs/ingestion_process_summary.md`:
  - document the Pass-3/4 request/response shapes and collision sub-step;
- `docs/taggraph_ingestion_architecture.md`:
  - show the post-Pass-4 guard before final validation/storage;
- deployment/runtime documentation that names the pipeline version, if any.

Documentation must use the exact schemas/enums from this plan and must not
describe comparison scores as automatic merges. Include:

- the one-time selection snapshot shared by prompt and validator;
- the strict v2 Pass-3/Pass-4 cached normalization provenance;
- the collision stage's `stage="pruning"` and
  `cache_stage="pruning_collision"` distinction;
- the four collision audit outcomes and list-valued canonicalization history;
- the durable `.ingestion_audit` sidecars and their no-source-text rule;
- the complete numeric metric names and `None`/`n/a` denominator behavior;
- the v1-to-v2 clean-rerun requirement and all-case manifest preflight;
- the bounded morphology policy and the rule that comparison tokens never
  rewrite persisted paths.

Add a documentation consistency test for pipeline version, metric names, and
enum values using their production constants as the source of truth. Also use
`rg` in verification to ensure obsolete v1 production strings and old Pass-4
schema examples do not remain in active documentation.

Do not change historical quality numbers until a clean v2 corpus is actually
generated and evaluated.

## Required verification commands

Run focused tests during development, then the complete relevant suite. At a
minimum:

```bash
pytest -q \
  tests/methods/tag_graph/ingestion/test_canonical_reuse.py \
  tests/methods/tag_graph/ingestion/test_collision_guard.py \
  tests/methods/tag_graph/ingestion/test_prompts.py \
  tests/methods/tag_graph/ingestion/test_validation.py \
  tests/methods/tag_graph/ingestion/test_mapping.py \
  tests/methods/tag_graph/ingestion/test_pruning.py \
  tests/methods/tag_graph/ingestion/test_pipeline.py
```

Then:

```bash
pytest -q \
  tests/methods/tag_graph/ingestion \
  tests/evaluations/ingestion \
  tests/evaluations/benchmarking/test_ingestion_runner.py \
  tests/evaluations/benchmarking/test_metrics_aggregation.py \
  tests/evaluations/benchmarking/test_taggraph_store.py \
  tests/evaluations/test_ingestion_canonical_reuse_quality.py \
  tests/evaluations/test_ingestion_quality_analysis.py
```

Run every affected benchmark golden/system test discovered by `rg` after prompt
and response-schema changes. Finally run the repository's complete local test
suite. If an environmental dependency makes that impossible, report the exact
command and blocker and do not claim full acceptance.

Also run:

```bash
python -m py_compile \
  src/methods/tag_graph/ingestion/contracts.py \
  src/methods/tag_graph/ingestion/canonical_reuse.py \
  src/methods/tag_graph/ingestion/collision_guard.py \
  src/methods/tag_graph/ingestion/prompts.py \
  src/methods/tag_graph/ingestion/validation.py \
  src/methods/tag_graph/ingestion/mapping.py \
  src/methods/tag_graph/ingestion/pruning.py \
  src/methods/tag_graph/ingestion/pipeline.py \
  src/methods/tag_graph/ingestion/metrics.py \
  src/methods/tag_graph/ingestion/decision_audit.py \
  src/methods/tag_graph/ingestion/runtime.py \
  src/methods/tag_graph/ingestion/manifest.py \
  src/evaluations/ingestion_canonical_reuse_quality.py \
  src/evaluations/ingestion_quality.py

git diff --check

rg -n 'four_pass_hierarchical_v1|four_pass_hierarchical_v2' src tests docs
rg -n '[[:blank:]]+$' \
  src/methods/tag_graph/ingestion \
  src/evaluations/ingestion \
  tests/methods/tag_graph/ingestion \
  tests/evaluations/ingestion
```

Classify and report every `rg` match rather than treating the command's output
as an automatic failure. The v1 audit allows only explicit negative fixtures
and historical documentation. The trailing-whitespace audit must produce no
matches in files changed by this implementation.

## Final acceptance checklist

The work is not complete until every item below is true.

- [ ] Only the allowlisted root alias is rewritten deterministically.
- [ ] Malformed paths remain unchanged before the shared validator rejects
      them, without a duplicated grammar drifting out of parity.
- [ ] Morphology/synonym features affect candidate discovery, not automatic
      semantic merging.
- [ ] Comparison features use true case-folding, general punctuation splitting,
      conservative non-fragmenting plural forms, and position-aware root
      exclusion.
- [ ] Every ranking score band, ceiling, tie-break, and limit boundary has an
      exact positive and negative test.
- [ ] Observed pottery, forest, action-tense, and temporal variants are shown as
      comparison candidates.
- [ ] Pass 3 and Pass 4 each compute one authoritative ontology selection per
      request; prompt and validator use the identical visible snapshot.
- [ ] Exact/strong selection priority, ancestor capacity, sibling bounds, and
      all tight-limit behavior match the normative algorithm.
- [ ] Live and cached Pass-3/Pass-4 normalization produce byte-equivalent
      canonical objects and identical rewrite metrics.
- [ ] Pass 4 explicitly records `reuse` or `new` for every final group.
- [ ] V1 response shapes and inconsistent canonical cache records are rejected
      under the strict v2 schema.
- [ ] Every new decision has a specific, validated reason.
- [ ] Suspicious new paths receive a focused collision check.
- [ ] The collision guard cannot invent a third path or silently fail open.
- [ ] Multi-batch guard failure is atomic, and retries/cache hits do not
      duplicate rewrites or metrics.
- [ ] Final regrouping preserves all candidate IDs and 5W categories.
- [ ] Merged groups preserve the complete ordered audit history of every
      contributing pre-merge group.
- [ ] Preference mirrors and aliases use the post-collision canonical base tag.
- [ ] Negation, quantity, condition, relationship, participant, temporal,
      location, and outcome distinctions are protected by negative tests.
- [ ] Existing-path reuse and new-path creation metrics are propagated to case
      and run summaries.
- [ ] Every successful v2 interaction has one valid atomic
      `.ingestion_audit` sidecar, and no sidecar contains source text or
      secrets.
- [ ] Every numeric turn/case/run metric and invariant matches the exact mapping
      table; undefined rates are `None`/`n/a`.
- [ ] Pipeline version is centralized and bumped to v2.
- [ ] v1 resume into v2 is rejected.
- [ ] The manifest contains exactly five prompt hashes, including collision,
      and every selected existing case is preflighted before mutation.
- [ ] Resume/cache rejection occurs before any mutable run output changes, and
      collision cache keys change with alternatives or grounded contents.
- [ ] Historical data/artifacts are unchanged.
- [ ] All focused, ingestion, evaluation, and affected golden tests pass.
- [ ] Documentation describes the implemented behavior and clean-rerun need.

## Handoff report expected from the implementation agent

The final implementation response must include:

1. a concise description of the implemented algorithm;
2. the exact deterministic root aliases enabled;
3. the exact comparison lexeme families enabled;
4. the final Pass-4 and collision response schemas;
5. files changed;
6. metrics added;
7. tests added/updated and exact pass counts;
8. confirmation that v1 resume is rejected;
9. confirmation that historical data was not modified;
10. any remaining risk that requires a clean model-backed canary rather than a
    unit test.

The implementation agent must not claim improved singleton or retrieval
metrics until a clean v2 ingestion has been run. Unit tests establish policy
behavior, not production-model quality.
