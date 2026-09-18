# Source-to-tag ingestion quality assessment

## Question this document answers

This assessment deliberately excludes retrieval scoring, weighting, ranking,
top-k selection, and answer generation. It asks only:

> Given a source dialogue turn, did ingestion create valid, source-supported,
> representative, reusable tags that could support future retrieval systems?

The answer for the current LoCoMo corpora is: **partly, but not well enough to
freeze the ingestion pipeline and treat retrieval as the only remaining work**.

## What “correctly ingested” does and does not mean

The current corpora are correctly ingested at the storage layer:

- all 5,882 source dialogue units exist in every corpus;
- every note body exactly preserves its rendered source dialogue;
- all notes parse; and
- every accepted Pass-1 concept has evidence matching its source turn.

Those results do **not** establish that the final tags are complete,
semantically ideal, canonical, or useful. The accepted-concept grounding result
tests support for what the pipeline retained; it does not prove that all
important concepts were retained or that Passes 3 and 4 mapped them well.

## Retrieval-independent tag assessment

| Dimension | Gemma | Qwen3-small | GPT-OSS |
| --- | --- | --- | --- |
| Tag syntax and parseability | Very good | Excellent | Very good |
| Accepted-concept grounding | Excellent | Excellent | Excellent |
| Important-fact recall proxy | Moderate | Good | Best of three |
| False-empty control | Weakest | Good | Best |
| Canonical reuse | Best of three, but weak | Weak | Weakest |
| Overall source-to-tag readiness | Moderate | Moderate | Moderate |

### Validity

- Gemma has six invalid `/none` placeholder paths; the same six uses are absent
  from their case ontologies.
- GPT-OSS has two invalid placeholder paths, `reason/unknown` and
  `person/unknown`, but they are present in their ontologies.
- Qwen has no invalid or ontology-orphan paths in the evaluated snapshot.
- All three corpora have zero exact duplicate `(category, tag)` assignments.
  Some canonical paths intentionally occur in more than one 5W category when
  Pass 4 merges candidates with different source categories; this is retained
  category provenance, not counted as a duplicate defect.

One Gemma preference index has five components because Python prepends
`preference/` to a valid six-component semantic base tag. The graph and tests
explicitly support this derived preference-index shape, so it is not treated as
a malformed LLM-generated tag.

These are deterministic final-output defects and do not depend on a retriever.

### Source support and coverage

Every accepted Pass-1 concept is supported by a contiguous source span. On the
2,363 LoCoMo gold-evidence assignments, final tags contain either a meaningful
non-participant question token or a gold-answer token at these rates:

| Coverage proxy | Gemma | Qwen3-small | GPT-OSS |
| --- | ---: | ---: | ---: |
| Non-participant question-token overlap | 57.55% | 61.74% | 62.34% |
| Gold-answer-token overlap | 63.56% | 67.71% | 68.90% |
| Question or answer overlap | 83.41% | 85.78% | 86.63% |

This is evidence that most final tags represent something relevant in the
source. It is a lexical proxy rather than a semantic correctness score: a valid
paraphrase can lack overlap, and generic shared vocabulary can overstate
coverage.

### False-empty decisions

Gold-evidence turns were marked `system/no_memory_worthy_content` 40 times by
Gemma, 10 times by Qwen, and twice by GPT-OSS. Gold annotations contain some
contextual and noisy cases, so these are review candidates rather than all being
automatically proven errors. Nevertheless, almost every candidate contains
meaningful question vocabulary in its preserved source body.

Clear examples include adoption encouragement, mental-health awareness, and
excitement about a dance-studio opening. A later retrieval algorithm cannot
reconstruct missing semantic tags for turns the ingestion pipeline declared
empty.

### Canonicality and future usefulness

| Canonicality measure | Gemma | Qwen3-small | GPT-OSS |
| --- | ---: | ---: | ---: |
| Mean tags per note | 3.30 | 4.51 | 5.27 |
| Unique final tags | 9,282 | 16,009 | 17,722 |
| Unique tags occurring once | 75.38% | 81.71% | 85.74% |
| Assignments per unique tag | 2.09 | 1.66 | 1.75 |

Singleton tags are not inherently wrong because some memories are genuinely
unique. At these rates, however, combined with very low cross-model agreement,
they are strong evidence that synonymous or near-synonymous concepts are not
being consolidated consistently. This is an ingestion/canonicalization concern,
not retrieval weighting.

GPT-OSS demonstrates the distinction particularly clearly. It retains the most
surface-level source information and makes the fewest empty decisions, but its
large, mostly one-off vocabulary is the least canonical. Gemma creates the most
reusable representation, but obtains that compactness partly by omitting more
source information. Qwen sits between them.

## Bottom-line conclusion

The tag extraction is promising and predominantly source-grounded, and the
resulting tags can provide useful signal to future lexical, graph, embedding,
or hybrid retrievers. The final tags are **not yet reliable enough to call the
source-to-tag stage complete**, for three reasons:

1. relevant turns can be incorrectly classified as having no memory-worthy
   content;
2. final paths are insufficiently canonical and reusable; and
3. deterministic final-output validity checks allow placeholder path components
   and did not guarantee ontology/note consistency in the historical outputs.

Retrieval scoring can be improved later, but it cannot fully repair missing tags
or make fragmented ontology paths canonical after the fact. Those problems
belong in ingestion.

## Remediation sequence

The fixes should be made and evaluated one at a time so their effects remain
attributable.

### 1. Enforce final tag invariants

Implementation status: **completed for future runs on 2026-08-12**. Final-stage
validation now rejects placeholder components such as `/none` and `/unknown`,
validates Python-derived preference indexes through their semantic base paths,
and regression tests verify that emitted tags survive an ontology reload. The
eight historical invalid tags remain in the pinned corpus so the evaluation
snapshot is not silently rewritten; a clean rerun is required to remove them.

Reject invalid LLM-generated path depth and placeholder components such as
`/none`; validate derived preference indexes against their semantic base paths;
and guarantee that every emitted tag exists in the committed ontology.
Add focused regression tests using the concrete defects found in this corpus.

Acceptance criteria:

- zero unparsable or invalid final paths;
- zero final tag uses absent from the persisted ontology;
- zero exact duplicate `(category, tag)` assignments, while allowing deliberate
  cross-category provenance; and
- a validation failure cannot leave a partially updated ontology or note.

### 2. Prevent false-empty ingestion

Implementation status: **completed for future runs on 2026-08-12**. The failure
was at the Pass-1/Pass-2 extraction decision, before mapping or ranking: an
explicit `{"concepts": []}` was previously accepted immediately, later causing
the runner to add `system/no_memory_worthy_content` and skip Passes 3 and 4.

Passes 1 and 2 now positively classify low-value social and task-management
text instead of prompting the model to omit it. Every response contains two
channels:

```json
{
  "concepts": [],
  "non_memory_tags": [
    {"tag": "generic_greeting", "evidence": "Hello"}
  ]
}
```

Allowed non-memory tags are `generic_greeting`,
`request_or_question_only`, `politeness_or_acknowledgement`,
`generic_encouragement`, `closing_or_filler`,
`one_off_task_instruction`, and `format_or_navigation_language`. Every tag
requires exact contiguous evidence from the current source. Both arrays may be
populated for a mixed turn, but they cannot both be empty. A bare empty response
is therefore a structural validation failure and is retried rather than being
accepted as a no-memory decision.

The prompt now says `"Good luck!"` is `generic_encouragement` and `"Hello!"` is
`generic_greeting`; it no longer tells the model simply to exclude those spans.
Support or judgment tied to a concrete subject remains a real concept—for
example, `"You'll be an awesome mom"` in an adoption discussion or pride tied
to joining a named mental-health charity race. Associated image captions may
contribute distinctive depicted content, while speaker identity or ownership
must remain source-supported.

After both extraction passes, `non_memory_tags` are excluded from the candidate
list. They are retained only in extraction metrics and cache envelopes for
auditing; they never enter Pass 3, Pass 4, the ontology, or note tags. If no
real user or assistant concepts remain, the normal pipeline result is
`system/no_memory_worthy_content`. Thus a valid generic turn takes one model
call instead of an extraction call plus a separate empty-verification call.

The extraction policy and schema versions are now `pass12_validation_v6` and
`pass12_concepts_schema_v3`, so older Pass-1/Pass-2 cache envelopes are
regenerated. Regression tests cover pure non-memory text, mixed real and
non-memory content, exact-evidence enforcement, rejection and recovery of a
bare empty response, cache behavior, and exclusion from mapping after Pass 2.
The historical evaluation snapshot and its false-empty counts remain unchanged;
measuring recall and noise improvements requires a clean controlled
re-ingestion.

The classification guard must still be measured against both the identified
gold-evidence empty turns and genuinely generic conversation. A controlled
rerun should manually adjudicate both recovered memories and any added noise.

Acceptance criteria:

- clear facts, preferences, goals, events, temporal statements, relationships,
  sentiment about a tracked subject, and useful image-caption content cannot be
  silently reduced to no-memory;
- the guard does not materially inflate tags on genuinely empty turns; and
- empty-decision reasons are recorded.

### 3. Improve canonical reuse without losing specificity

Implementation status: **completed for future runs**. Four-pass canonical tag reuse and group resolution were implemented across Phases 1–8; Phase 9 added canonical reuse quality evaluation and reporting (`feat(evaluations): report canonical reuse ingestion quality`). Pass 4 runs a focused group-resolution stage that evaluates semantically similar proposed tags before ontology writes. Resolution decisions are recorded per-interaction in a canonical decision audit sidecar (`.ingestion_audit/<sha256_of_interaction_id>.json`), committed atomically before note storage (sidecar-before-storage ordering). Canonical reuse quality is reported separately from retrieval performance; it does not measure evidence-grounded coverage/specificity or prove retrieval improvement.

Key quality measures: `reused_existing`, `created_new`, `resolution_groups`, `deterministic_groups`, `model_resolved_groups`, `model_resolution_rate`, `merge_factor`. Aggregated case metrics include `pass4_reused_existing`, `pass4_created_new`, `pass4_resolution_groups`. Resolution outcome labels: `reuse_existing`, `retain_proposed`, `capacity_retained_proposed`, `exact_existing`, `exact_proposed`, `isolated_new`. `capacity_retained_proposed` identifies a lossless Pass 4 capacity fallback rather than a model-approved merge. Audit stage keys: `"user_concepts"`, `"assistant_concepts"`, `"mapping"`, `"pruning"` with statuses `"LIVE"`, `"cache"`, `"skip"`.

The tag value `"n/a"` is a forbidden placeholder in the ingestion taxonomy (`FORBIDDEN_EMPTY_TAGS`). Quality measures that are undefined when V2 audit data is unavailable are `null` in JSON output and displayed as `"n/a"` in the human summary. In non-strict quality evaluation (`strict=False`), an orphan sidecar — one whose interaction ID has no matching committed note — produces an observable warning but contributes no audits, outcomes, metrics, or samples; in strict evaluation (`strict=True`), invalid or orphan audits raise `CanonicalReuseQualityError`. The candidate content (`"candidate_content"`) and all other source text are not stored in sidecars or quality output.

Make reuse of semantically equivalent existing paths a measurable Pass-3/4 objective. Detect normalized aliases and near-duplicate candidate paths before creating another ontology node. Do not force genuinely different facts into a broad shared tag merely to improve reuse statistics.

Acceptance criteria:

- substantially lower singleton and near-duplicate rates on a clean paired run;
- no loss of negation, quantity, temporal detail, relationships, or conditions;
- improved consistency on repeated concepts across turns; and
- manual audit confirms that increased reuse is semantic consolidation rather
  than overgeneralization.

### 4. Audit semantic preservation and 5W assignment

Perform a blinded source-to-final-tag audit independent of retrieval. Score
source faithfulness, important-fact coverage, atomicity, 5W correctness,
semantic fit, and canonical consistency. This closes the gap left by lexical
proxies and incomplete Pass-1-to-Pass-4 lineage.

Acceptance criteria:

- a fixed, reproducible sample and rubric;
- model identity hidden during review;
- concrete error labels for every material defect; and
- precision and coverage estimates with uncertainty, not a single opaque score.

### 5. Preserve candidate-to-final-tag lineage

Persist a compact trace joining each accepted source-grounded candidate to its
Pass-3 proposal, Pass-4 canonical tag, category, merge decision, and final note.

Acceptance criteria:

- every final tag can be traced to one or more grounded candidates;
- every accepted candidate has an observable retained, merged, or rejected
  outcome; and
- future evaluations can distinguish extraction loss from mapping and
  consolidation loss without guessing.

### 6. Rerun a controlled ingestion comparison

After fixes 1–5, regenerate all compared corpora from empty roots with the same
code, prompts, model endpoints, scheduling policy, and data snapshot. Resumed
production outputs should not be used as the final scientific comparison.

## Relationship to the full report

The complete measurements, retrieval-mediated attribution, examples,
limitations, commands, and artifact hashes remain in
`docs/ingestion_evaluation_report.md`. This document is the focused conclusion
for source-to-tag quality and the ordered ingestion remediation checklist.
