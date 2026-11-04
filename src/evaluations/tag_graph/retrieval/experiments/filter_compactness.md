# Filtering compactness audit

This audit sits between Experiments 3 and 5. It reconstructs the frozen note
candidate policy that ranking consumes and asks:

> How many notes survive filtering when the annotated evidence is preserved?

The audit calls surviving notes **unannotated survivors** rather than false
positives. LoCoMo contains sparse and occasionally imperfect evidence labels,
and some unannotated notes can provide useful context.

## Run

```bash
.venv/bin/python -m src.evaluations.tag_graph.retrieval.experiments.filter_compactness
```

The default command reads the frozen Qwen3-small Experiment 3 candidate files,
including the supplemental completed S-Cleaned cases, and evaluates the same
held-out query keys used by the corrected Experiment 5 ranking. It writes:

- `artifacts/evaluation_results/reviewer_full/qwen3-small/filter_compactness_audit/summary.csv`
- `artifacts/evaluation_results/reviewer_full/qwen3-small/filter_compactness_audit/per_query.csv`
- `artifacts/evaluation_results/reviewer_full/qwen3-small/filter_compactness_audit/noisiest_queries.csv`
- `artifacts/evaluation_results/reviewer_full/qwen3-small/filter_compactness_audit/run.json`

## Current held-out result

| Benchmark | Queries | Any gold | Every gold | Mean gold notes | Mean candidates | Mean retained | Mean unannotated survivors | Candidates per gold |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ATANT | 1,306 | 100.00% | 99.39% | 1.50 | 5.21 | 83.45% | 3.71 | 3.5x |
| LoCoMo | 893 | 99.78% | 99.55% | 1.43 | 451.98 | 87.09% | 450.55 | 316.1x |
| LongMemEval oracle | 327 | 100.00% | 100.00% | 1.83 | 10.44 | 97.33% | 8.61 | 5.7x |
| LongMemEval S-Cleaned | 324 | 100.00% | 100.00% | 1.89 | 171.71 | 69.23% | 169.82 | 90.8x |

The current filter is a high-recall safety net. It is not yet a compact filter,
especially on LoCoMo and S-Cleaned.

## Why unannotated notes survive

The current completeness-first dense channel uses independent hierarchy
levels, an absolute cosine threshold of `0.15`, and a union over every matching
tag. Four recurring causes account for the broad pools.

### Low threshold selects most tag paths

For LoCoMo `conv-43_q127`, “What does John write on the whiteboard to help him
stay motivated?”, 2,127 of 2,304 leaf tags pass the threshold. All 680 notes in
the case survive even though one note is annotated as evidence.

### A shared entity is sufficient

An unannotated note about John reading a book survives the whiteboard query.
Its unrelated paths receive a `0.434` level score through the single component
`what: john`. Person identity is useful evidence, but it is too broad to act as
the sole admission reason in a long case.

### Placeholder paths are already excluded

The raw note headers can contain values such as `who:n/a`, but the shared
feature and tag-node builders exclude placeholder and empty paths before
lexical or dense matching. They therefore do not explain the oversized
candidate pools measured here.

### A real word can match the wrong relation

For S-Cleaned `6e984302`, the query asks what the user bought as an investment
for a competition. An unrelated remote-work note survives through the path
component `technology investment`, with a `0.408` level score. The match is
semantic but does not satisfy the complete relation in the question.

Some large pools are topically coherent. For the oracle question “Which pair
of shoes did I clean last month?”, all 29 notes survive; the case itself is
dominated by shoes and shoe care. A compact filter must prefer the specific
action, object, and time relation over the general topic.

## Channel diagnosis

Dense matching supplies most of the recall recovery and most of the extra
notes. On the Experiment 5 held-out S-Cleaned queries, dense matching adds
about 108 notes per query beyond lexical matches, while 18 queries need some
dense-only gold evidence. On LoCoMo it adds about 80 notes per query, while 28
queries need some dense recovery. The 5W fallback activates only for 41
held-out ATANT queries and recovers two additional answer-marker notes. It is
not the source of the large LoCoMo and S-Cleaned pools.

## Follow-up sweep

The follow-up sweep is implemented in
[`filter_compactness_sweep.py`](filter_compactness_sweep.py), with results and
interpretation in
[`filter_compactness_sweep.md`](filter_compactness_sweep.md). It preserves
every annotated evidence note as the primary objective and then minimizes the
number of surviving notes.

It tests these changes as explicit ablations:

1. Replace “one matching level is enough” with specificity-weighted evidence.
   Repeated entities and broad relation names receive lower weight than rare
   leaf values and complete paths.
2. Use competition within each inferred 5W facet. Keep tags near the best score
   for the query and suppress generic siblings.
3. Start with a compact, high-confidence tag filter. Add a small ranked recovery
   set from whole-note embeddings or BM25 when filter confidence is low.
4. Sweep score thresholds, score margins, and recovery sizes. Report both a
   completeness operating point and a compact operating point.

The current result finds no compact uniform replacement that preserves the
current filter on evaluation data. Current plus dense top-96 body-fringe
recovery reaches observed 100% every-gold coverage on all three exact-evidence
benchmarks, but retains 93.27% of LoCoMo notes. Final answer accuracy remains a
downstream validation metric.
