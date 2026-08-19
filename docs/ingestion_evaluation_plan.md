# LoCoMo three-model ingestion evaluation plan

## Purpose

This document defines how to evaluate the completed LoCoMo four-pass ingestion
outputs for:

- `openai/gemma`;
- `openai/qwen3-small`; and
- `openai/gpt-oss`.

The evaluation must answer two separate questions:

1. Did each run produce a complete, internally valid, source-faithful corpus?
2. Which resulting corpus is most useful for retrieval and downstream LoCoMo
   question answering?

File counts alone cannot answer either question. Likewise, downstream QA alone
cannot reveal whether a good score came from a sound ontology or from accidental
lexical overlap. The evaluation therefore combines deterministic integrity
checks, stage- and note-level quality analysis, ontology analysis, gold-evidence
retrieval, downstream QA, and a blinded qualitative audit.

This document is the plan only. It intentionally does not contain model rankings
or quality conclusions yet.

## Evaluation snapshot

The planned analysis is pinned to the following local dataset checkout:

```text
data/four_pass_ingestion
Hugging Face dataset: TGMR/four_pass_ingestion
dataset commit: 49d0b9cda
benchmark input: benchmark/locomo/data/locomo10.json
```

The initial inventory at that commit is:

| Item | Count |
| --- | ---: |
| LoCoMo conversations/cases | 10 |
| Source dialogue units | 5,882 |
| QA questions | 1,986 |
| QA category 1, multi-hop | 282 |
| QA category 2, temporal | 321 |
| QA category 3, open-domain | 96 |
| QA category 4, single-hop | 841 |
| QA category 5, adversarial/unanswerable | 446 |
| Manifests per model | 10 |
| Markdown notes per model, excluding `ontology.md` | 5,882 |

All three models therefore appear complete at the coarse file-count level. The
first evaluation phase will independently verify this and will not assume that
one file necessarily means one correct source unit.

## Comparison caveat: this is a resumed production run

The three corpora were not generated as a perfectly controlled, one-shot model
comparison:

- GPT-OSS completed all 5,882 dialogue units before the contract fixes.
- Qwen3-small had 5,878 units before the fixes and resumed the remaining four.
- Gemma had 3,795 units before the fixes and resumed the remaining 2,087.
- Existing compatible caches and notes were intentionally reused.
- The fixes altered Pass 3 reserved-preference recovery and the canonical Pass 4
  response shape/duplicate-key handling. They did not turn the resumed run into
  a fresh extraction of every prior unit.

Consequently, the final report will describe the observed quality of the three
deployed corpora. It will not claim that every difference is caused solely by
the base model. The analysis will label pre-fix and resumed output cohorts using
the dataset Git history wherever file provenance can be recovered, and it will
report cohort-stratified results for Gemma in particular. If a clean scientific
model comparison is later required, all three models must be rerun from empty
output roots with the same code commit, prompts, scheduling policy, and model
endpoint versions.

## Principles

1. **Preserve the evidence.** Analysis is read-only with respect to
   `data/four_pass_ingestion`. Generated tables and reports go elsewhere.
2. **Pin provenance.** Every result records source commit, dataset commit,
   command, configuration, random seed, and evaluation date.
3. **Compare paired units.** Models are compared on the same source turns and
   QA questions, not on unrelated samples.
4. **Separate correctness dimensions.** Completeness, precision, coverage,
   ontology consistency, retrieval, QA, and operational efficiency remain
   separate scorecard rows. A single weighted score would hide important
   failure modes.
5. **Use gold evidence when available.** LoCoMo QA annotations identify source
   dialogue IDs, providing a stronger retrieval test than lexical similarity to
   the answer alone.
6. **Do not mistake recovery artifacts for final errors.** Historical
   `*.failed-*` files measure operational instability. They do not by themselves
   mean the final accepted note is wrong.
7. **Report uncertainty.** Aggregate metrics include both micro averages and
   conversation-level macro averages, with confidence intervals clustered by
   conversation where feasible.

## Phase 0: build a reproducible turn-level inventory

Create a read-only analysis command, tentatively
`scripts/analyze_locomo_ingestion.py`, that produces normalized JSON/CSV tables
without modifying the data checkout.

The core turn table will contain one row per `(model, case_id, source_id)` and
include:

- source session and dialogue ID;
- source speaker and source text/caption;
- note filename and note body;
- tags split into `who`, `what`, `when`, `where`, `why`, and `extra`;
- flattened canonical tags and tag depths;
- whether the turn has no surviving tags;
- ontology membership for every tag;
- manifest and prompt/config provenance;
- pre-fix/resumed cohort when recoverable from Git history;
- retry, validation-repair, and failed-artifact counts associated with the turn;
- extraction diagnostics associated through the cached `_extraction.source_hash`
  when available.

The script will use the repository's LoCoMo adapter and note-identity utilities
instead of inventing a second source-ID mapping. All joins will assert uniqueness;
ambiguous joins will be reported rather than silently guessed.

Planned raw outputs:

```text
artifacts/ingestion_evaluation/locomo_49d0b9cda/inventory.json
artifacts/ingestion_evaluation/locomo_49d0b9cda/turns.csv
artifacts/ingestion_evaluation/locomo_49d0b9cda/tags.csv
artifacts/ingestion_evaluation/locomo_49d0b9cda/qa_results/
artifacts/ingestion_evaluation/locomo_49d0b9cda/audit_sample.csv
```

The final human-readable report will be written to:

```text
docs/ingestion_evaluation_report.md
```

## Phase 1: completeness, integrity, and contract checks

These are hard gates. A corpus that fails them is not considered production
valid even if its retrieval score is good.

### 1.1 Source-to-note coverage

For each model and case:

- exactly one note must resolve to every one of the 5,882 source dialogue units;
- there must be no duplicate source identities;
- there must be no unexpected note identities;
- all ten case manifests must exist and agree on benchmark, provider, model,
  rendering mode, input modality, pipeline version, and note identity version;
- the note body must preserve the rendered source unit exactly, apart from the
  deterministic Markdown wrapper and documented caption rendering;
- session/date metadata and source IDs must resolve back to the correct LoCoMo
  record.

### 1.2 Note and ontology validity

For every note:

- the 5W+Extra header must parse;
- category values must be valid tag lists or the documented `n/a` placeholder;
- tag paths must satisfy the production syntax and depth rules;
- there must be no duplicate tag within a category after normalization;
- every emitted tag must appear in that case's `ontology.md`;
- `ontology.md` must contain no malformed path and no contradictory tree
  placement for the same complete tag;
- programmatic `preference/<base_tag>` mirrors must have a retained base tag and
  must not be invented for a non-preference candidate where provenance is
  observable.

### 1.3 Run termination and failure records

For each model, summarize:

- natural completion versus termination;
- terminal and fatal case records;
- deferred-retry state at completion;
- validation failures and recovery rate;
- provider errors and timeout rate;
- failed-response artifact count, unique payload count, and duplication ratio;
- total prompt/completion tokens when logs provide them.

Historical failed artifacts will be kept in this operational section and will
not be counted as accepted-output errors.

## Phase 2: extraction and grounding quality

This phase evaluates whether Pass 1/2 selected the right information before
ontology mapping could affect it.

### 2.1 Automated grounding checks

Parse accepted cached concept responses and their `_extraction` diagnostics.
For concepts that can be associated with a source unit:

- verify that evidence is one contiguous span from the designated current
  source text;
- count raw concepts, accepted concepts, duplicates, safe repairs, LLM repairs,
  hard-invalid concepts, rejected concepts, and zero-concept turns;
- measure type and 5W category distributions;
- flag normalization that drops negation, quantities, dates, durations,
  frequencies, locations, named entities, or relationships present in evidence;
- flag suspicious content tokens or named entities that do not occur in the
  evidence/current text or resolvable previous context.

The last two checks generate review candidates; they are not automatic proof of
hallucination because normalized content may legitimately resolve pronouns or
paraphrase evidence.

### 2.2 Coverage checks anchored to gold QA

For every evidence-bearing QA item (categories 1–4), locate its annotated
dialogue units and test whether their final notes retain tags corresponding to
the important question and answer dimensions. Report separately for:

- people/entities;
- events/actions/objects;
- dates, time, duration, and frequency;
- locations;
- causes, goals, and reasons;
- negation, quantities, and distinguishing attributes.

This analysis provides a task-grounded estimate of extraction recall. It will
not require exact string equality between an answer and a tag; semantic cases
that cannot be judged deterministically go to the blinded audit.

### 2.3 Stage observability limitation

The canonical notes expose final categorized tags, while cache files expose raw
stage responses. They do not provide a permanent, explicit per-turn lineage
record from every accepted Pass 1/2 candidate through Pass 3 and Pass 4 to every
final tag. Candidate-to-tag lineage will be reconstructed only when source hash,
request lifecycle, candidate IDs, and accepted response shapes make the join
unambiguous.

Ambiguous lineage will be marked `not_observable`; it will not be guessed. The
final report will include a recommendation for a compact accepted-turn trace
artifact if this materially limits diagnosis.

## Phase 3: final tag and ontology quality

### 3.1 Descriptive statistics

Report by model and case:

- tags per turn overall and by 5W+Extra category;
- percentage of turns with zero surviving tags;
- unique canonical tags;
- tag reuse ratio and singleton-tag rate;
- tag path depth distribution;
- ontology branch count, depth, and branch-size concentration;
- preference mirror frequency;
- overlap between models on identical source turns.

Large tag counts are not inherently better. High singleton rates may indicate
fragmentation, while excessive reuse may indicate overly broad tags.

### 3.2 Consistency and canonicalization

Detect and review:

- near-duplicate tags that differ only in wording, inflection, word order,
  punctuation, or parent choice;
- likely synonyms split across multiple paths;
- the same leaf placed beneath inconsistent semantic parents;
- broad tags reused for semantically unrelated source units (collisions);
- specific facts collapsed into tags that lose negation, quantity, temporal
  detail, relationship, condition, or outcome;
- tags that encode an entire sentence instead of a reusable concept;
- inappropriate `n/a`, `none`, `unknown`, category prefixes, or reserved
  preference paths.

Candidate pairs for semantic review will be generated using normalized token
similarity and embeddings only as triage. Final error counts will come from
rule-based certainty or manual adjudication, not from similarity thresholds
alone.

### 3.3 Cross-model agreement

On every shared source turn, compare:

- exact normalized tag overlap;
- leaf-token overlap;
- parent-branch overlap;
- 5W category agreement;
- tag-count disagreement;
- zero-tag versus nonzero-tag disagreement.

Agreement is diagnostic, not ground truth. A majority can be consistently
wrong. The highest-disagreement turns will feed the qualitative sample.

## Phase 4: gold-evidence retrieval evaluation

Run the same retrieval implementation and configuration against each model's
pre-extracted root. The primary comparison will use the production `tag_graph`
retriever with fixed LoCoMo defaults and fixed cutoffs. A secondary
`tag_graph_tfidf` run will test whether conclusions depend on the exact tag
scoring mode.

For QA categories 1–4, report:

- MRR;
- Hit@1, Hit@3, and Hit@5;
- Recall@1, Recall@3, and Recall@5;
- complete-evidence recall for multi-hop questions;
- results by QA category, case, and evidence-set size.

Category 5 is adversarial/unanswerable and generally has no positive evidence
target. It must not be assigned an artificial retrieval recall of zero. Instead,
report distractor retrieval characteristics and evaluate correct abstention in
the answer phase.

Retrieval-only evaluation is run first because it is deterministic and does not
make model API calls. Commands, environment-independent settings, and result
hashes will be recorded in the report.

## Phase 5: controlled downstream QA evaluation

After retrieval-only results are stable, run answer generation with one fixed
answer model, prompt, temperature, context limit, and endpoint configuration for
all three corpora. The ingestion model must not also vary as the answer model;
otherwise extraction and answer-generation effects would be confounded.

Report:

- official/compatible LoCoMo answer F1 and exact match;
- correct abstention for category 5;
- scores by question category and conversation;
- answer failure/error rate;
- paired question-level differences between corpora.

Include two controls if feasible:

1. **Gold-evidence oracle:** give the answer model the annotated source evidence
   to estimate the answer model's upper bound independent of retrieval.
2. **Body-only lexical baseline:** retrieve the same notes without ontology
   expansion to estimate how much value the extracted tags add beyond original
   dialogue text.

Any API-backed QA run requires an explicit record of model/version and settings.
If cost is material, run a fixed seeded pilot covering all ten cases and QA
categories before the full 1,986-question evaluation.

## Phase 6: blinded qualitative audit

Quantitative retrieval measures do not fully test hallucination, atomicity,
category assignment, or semantic tag quality. Use a shared, deterministic sample
of 150 source dialogue units, yielding 450 model outputs:

| Stratum | Shared source units | Purpose |
| --- | ---: | --- |
| Gold QA evidence turns | 50 | Task-relevant coverage and detail preservation |
| Highest cross-model disagreement | 50 | Find model-specific omissions and ontology choices |
| Turns with retries/repairs/recovery | 25 | Test whether operational difficulty harmed accepted output |
| Uniform random sample, fixed seed | 25 | Estimate ordinary-case quality without only studying failures |

Sampling will cover all ten conversations and all applicable QA categories.
Model names will be hidden and output order randomized during review.

Each output receives a 0–2 rating on each dimension:

| Dimension | 0 | 1 | 2 |
| --- | --- | --- | --- |
| Source faithfulness | Unsupported or meaning-changing | Minor unsupported/ambiguous normalization | Fully supported |
| Important-fact coverage | Major retrievable facts missing | Partial coverage | Important explicit facts retained |
| Atomicity | Concepts improperly fused/duplicated | Minor granularity issue | Appropriate semantic units |
| 5W category correctness | Material category errors | Mixed/minor error | Categories appropriate |
| Tag semantic fit | Wrong or meaning-losing tag | Related but broad/awkward | Specific and meaning-preserving |
| Canonical consistency | Collision/fragmentation likely | Uncertain/minor inconsistency | Reuses or creates ontology path appropriately |
| Retrieval usefulness | Tags likely mislead retrieval | Some useful signal | Strong discriminating retrieval signal |

For every score below 2, record a concrete error label and short rationale.
Examples include `hallucination`, `missing_entity`, `lost_negation`,
`lost_temporal_detail`, `wrong_5w`, `overbroad_tag`, `ontology_fragmentation`,
and `unnecessary_tag`.

If only one reviewer is available, a second pass will re-score a seeded 20% of
the sample after model identities remain hidden and report intra-rater agreement.
If a second reviewer is available, both score that overlap and report agreement
before adjudicating disagreements.

## Phase 7: operational efficiency and reliability

Quality must be interpreted alongside the cost of obtaining it. From logs and
cache metadata, report per model:

- live provider request count by pass;
- cache-hit rate during resume;
- input and output tokens;
- validation retry and evidence-repair rates;
- transient provider retry count;
- deferred attempts and terminal failures;
- unique versus duplicate failed responses;
- elapsed run time where timestamps are reliable;
- notes and QA retrieval gain per million tokens, if token totals are complete.

The earlier unbounded retry incident will be reported as historical operational
behavior, not silently attributed to final extraction quality.

## Statistical treatment

- Report both micro averages over questions/turns and macro averages over the
  ten conversations.
- Use paired comparisons because each model processes the same source units and
  questions.
- Bootstrap confidence intervals by conversation rather than treating all 1,986
  questions as fully independent.
- For binary paired outcomes such as Hit@5, report discordant counts and a paired
  test/effect size when useful.
- Do not declare a universal winner from a small aggregate difference whose
  interval overlaps zero or whose direction changes by QA category.
- Preserve per-case results so one large conversation cannot hide failures in
  another.

## Final scorecard and recommendation rule

The report will contain separate rows for:

1. structural integrity;
2. extraction faithfulness;
3. important-fact coverage;
4. 5W classification;
5. tag semantic quality;
6. ontology consistency;
7. gold-evidence retrieval;
8. downstream QA;
9. operational reliability; and
10. token/time efficiency.

No opaque weighted total will be used. A deployment recommendation will follow
this order:

1. reject any corpus with unresolved integrity or source-fidelity failures;
2. prioritize gold-evidence retrieval and downstream QA on the intended task;
3. use blinded precision/coverage and ontology consistency to explain and
   validate the quantitative result;
4. use reliability and efficiency to break close quality ties;
5. state category-specific recommendations when no model dominates overall.

## Execution sequence after plan approval

1. Pin and verify the source and dataset commits.
2. Implement the read-only inventory/analyzer with tests for note/source joins
   and tag parsing.
3. Run integrity and operational analyses over all 17,646 notes.
4. Run ontology and cross-model analyses over all shared source units.
5. Run deterministic retrieval-only evaluation for each corpus.
6. Generate the fixed qualitative sample and perform the blinded audit.
7. Review the intermediate results and decide whether the full API-backed QA
   evaluation is warranted or whether a pilot should run first.
8. Run controlled QA evaluation if approved.
9. Write `docs/ingestion_evaluation_report.md`, including reproducible commands,
   limitations, findings, examples, and prioritized improvement proposals.

## Expected deliverables

- a tested, read-only analysis script;
- machine-readable inventory, tag, retrieval, QA, and audit tables;
- a detailed evaluation report with model-by-model and case-by-case findings;
- a short deployment recommendation;
- a prioritized list of pipeline, prompt, validation, ontology, and observability
  improvements supported by specific examples from the completed corpora.

