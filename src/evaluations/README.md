# Evaluations

This package runs benchmark ingestion and retrieval/answer evaluation for
LongMemEval, ATANT, and LoCoMo.

For a clean-clone reproduction of the paper's TagGraph retrieval study, use
the repository-level [`REPRODUCIBILITY.md`](../../REPRODUCIBILITY.md). It
provides one command to download and verify pinned inputs and one runner for
Experiments 1–7. The material below documents the broader evaluation package.

The planned component experiments for the Qwen3-small
`relation_hierarchy_v1` corpora are cataloged in
[`tag_graph/retrieval/EXPERIMENTS.md`](tag_graph/retrieval/EXPERIMENTS.md). The
catalog treats the experimental questions equally and does not assume the
organization of the current paper draft. Its
`tag_graph/retrieval/experiments/` modules are method-specific experiments;
the catalog records which commands have been implemented.

The first relation-hierarchy experiment is the read-only gold-source and
answer-presence audit. The second evaluates normalization and query-to-tag
matching with tag-only candidates across the completed Qwen3-small corpora,
including 490 complete LongMemEval-S-cleaned cases. Neither experiment performs
ranking. Each public runner has a same-name Markdown report beside it:

```bash
python -m src.evaluations.tag_graph.retrieval.experiments.source_coverage --help
python -m src.evaluations.tag_graph.retrieval.experiments.query_to_tag_matching --help
```

## Public commands

```bash
python -m src.commands.ingest_benchmark --help
python -m src.evaluations.evaluate_benchmark --help
python -m src.evaluations.evaluate_session_filter --help
python -m src.evaluations.evaluate_session_ranking --help
python -m src.evaluations.evaluate_tag_prior --help
python -m src.evaluations.evaluate_tag_candidates --help
```

## Downstream answer protocols

`evaluate_benchmark` keeps answer generation in the evaluation layer. A
retriever supplies ranked `RetrievedNote` objects; the benchmark selects how
those notes are presented to one shared reader model and how its answer is
scored. Generated TagGraph header lines are removed from the reader context,
while note dates, source sessions, retrieval ranks, and note bodies are
retained. This prevents method-specific tags from being exposed as hidden
answer instructions while preserving the evidence found through those tags.

| Benchmark | Reader protocol | Default output limit | Primary answer score |
| --- | --- | ---: | --- |
| LongMemEval | Dated JSON notes with Chain-of-Note reasoning; `--reading-method direct` is the reader ablation | 800 tokens | Official binary LLM judge accuracy |
| LoCoMo | Released short-answer prompt, approximate-date instruction for category 2, and deterministic answer choices for category 5 | 50 tokens | Released category-aware stemmed F1 |
| ATANT | Concise extractive answer preserving literal names, numbers, and phrases | 64 tokens | Case-insensitive all-required-substrings pass rate |

Use the same reader provider and model for every retrieval method in a
comparison. With `--llm openai`, the default reader is `gpt-4.1-mini`.
LongMemEval additionally defaults to the released judge model
`gpt-4o-2024-08-06`; override it with the `--judge-*` options only for a
declared judge ablation. LoCoMo and ATANT use deterministic scorers and do not
make a judge call. All benchmarks also write diagnostic token F1 and exact
match beside the primary `answer_score` column.

The CLI loads the repository `.env` without overriding exported values. An
explicit `--api-key` takes precedence; otherwise it uses the first numbered
key for the selected provider, such as `OPENAI_API_KEY_1`, and then falls back
to the singular provider key.

Example LongMemEval answer run:

```bash
.venv/bin/python -m src.evaluations.evaluate_benchmark \
  --benchmark longmemeval \
  --dataset benchmark/longmemeval/longmemeval_s_cleaned.json \
  --preextracted-dir PATH_TO_CASE_DIRECTORIES \
  --method tag_graph \
  --llm openai --model gpt-4.1-mini \
  --reading-method chain-of-note \
  --judge-llm openai --judge-model gpt-4o-2024-08-06 \
  --output artifacts/evaluation_results/longmemeval_answers.csv
```

For retrieval-only comparisons, pass `--retrieval-only`; no reader or judge
client is constructed. The CSV contains `answer_score`, `answer_f1`, and
`answer_em`. Its metadata sidecar records the resolved reader protocol,
reader model, and judge model.

`evaluate_session_filter` is the read-only first stage of the LongMemEval
retrieval study. It groups frozen v6 Qwen3-small notes by source session,
compares unordered candidate sets with gold session IDs, and writes a
retention-versus-candidate-count curve. It excludes cases with substantive
user turns skipped by the historical positional adapter. See
[`docs/longmemeval_v6_session_filter_report.md`](../../docs/longmemeval_v6_session_filter_report.md)
for the preliminary result and reproduction command. Ranking and answer
generation are outside this command.

`evaluate_session_ranking` applies one fixed session-level body-and-tag IDF
ranker after each filter and measures gold-session coverage at top-k. See
[`docs/longmemeval_v6_session_ranking_report.md`](../../docs/longmemeval_v6_session_ranking_report.md)
for the preliminary comparison.

`evaluate_tag_prior` keeps the body-or-tag candidate union and sweeps a
tag-match ranking bonus, including a strict tag-first setting. It measures
MRR and gold-session coverage, and selects a bonus on development all-gold@5. See
[`docs/longmemeval_v6_tag_prior_report.md`](../../docs/longmemeval_v6_tag_prior_report.md)
for the preliminary result.

`evaluate_tag_candidates` separates query-to-tag selection from expansion to
sessions. It compares fixed-depth, full-path, deepest-backoff, mixed-depth,
specificity, and branch-diverse strategies across tag budgets, then evaluates
a soft bonus for sessions reached through selected tags. See
[`docs/longmemeval_v6_tag_candidate_report.md`](../../docs/longmemeval_v6_tag_candidate_report.md)
for the exploratory comparison.

Deprecated ingestion commands and imports have been removed; use
`ingest_benchmark` for every supported benchmark. The evaluation-only
`offline_eval` compatibility command remains available. See
[`docs/evaluation_compatibility.md`](../../docs/evaluation_compatibility.md)
for the remaining evaluation aliases and removal criteria.

## Ingestion CLI exit codes

The `python -m src.commands.ingest_benchmark` command returns standard process exit codes to communicate run completeness to container runners (e.g., Kubernetes Jobs) and deployment scripts:

| Exit code | Meaning |
| :---: | :--- |
| `0` | **Complete success**: Every selected benchmark case completed successfully (`summary.is_complete`). |
| `1` | **Validation / fatal error**: Post-parsing validation failure, invalid configuration, non-existent dataset, 0 selected cases, or fatal runtime exception. |
| `2` | **Terminal case failures / incomplete dataset**: The scheduler finished processing all cases, but one or more terminal case failures remain (`failed_cases > 0`). |

> [!NOTE]
> Command-line parsing errors and `--help` are handled directly by `argparse`, exiting with status `2` on syntax errors and `0` on `--help`.

## Multi-key ingestion

`--workers` specifies workers per authentication slot. An authentication slot
is each repeated explicit `--api-key`, or one provider/environment default
when no explicit key is supplied.

Environment or provider-default authentication uses one slot:

```bash
python -m src.commands.ingest_benchmark \
  --benchmark longmemeval \
  --dataset benchmark/longmemeval/longmemeval_s_cleaned.json \
  --output-root data/four_pass_ingestion/longmemeval/longmemeval_s_cleaned/tag_graph/openai/qwen3-small \
  --provider openai \
  --model qwen3-small \
  --workers 8
```

This provides one default-authentication slot and eight total workers. One
explicit key also provides one slot and eight total workers:

```bash
python -m src.commands.ingest_benchmark \
  --benchmark longmemeval \
  --dataset benchmark/longmemeval/longmemeval_s_cleaned.json \
  --output-root data/four_pass_ingestion/longmemeval/longmemeval_s_cleaned/tag_graph/openai/qwen3-small \
  --provider openai \
  --model qwen3-small \
  --api-key "$API_KEY_A" \
  --workers 8
```

Repeat `--api-key` to add authentication slots:

```bash
python -m src.commands.ingest_benchmark \
  --benchmark longmemeval \
  --dataset benchmark/longmemeval/longmemeval_s_cleaned.json \
  --output-root data/four_pass_ingestion/longmemeval/longmemeval_s_cleaned/tag_graph/openai/qwen3-small \
  --provider openai \
  --model qwen3-small \
  --api-key "$API_KEY_A" \
  --api-key "$API_KEY_B" \
  --workers 8
```

This provides two slots, eight workers per slot, and sixteen total workers.
Workers 0–7 use the first slot and workers 8–15 use the second. Each worker
remains bound to its authentication slot for the run, while cases are
dynamically assigned to whichever worker becomes available. Keys therefore
need not process equal numbers of cases, and cases are not statically
partitioned into key-specific batches.

When numbered keys are loaded from `.env`, an inclusive 1-based range can
select a non-overlapping subset for one process:

```bash
# Uses OPENAI_API_KEY_1 through OPENAI_API_KEY_5.
python -m src.commands.ingest_benchmark ... \
  --api-key-start 1 \
  --api-key-end 5

# Uses OPENAI_API_KEY_6 through OPENAI_API_KEY_10.
python -m src.commands.ingest_benchmark ... \
  --api-key-start 6 \
  --api-key-end 10
```

The same selection applies to repeated `--api-key` values in command-line
order. Either boundary may be omitted to select from the first key or through
the last key. Key ranges isolate provider credentials only; concurrent runs
must also target different benchmarks or non-overlapping case selections to
avoid writing the same case directory at the same time.

Multiple explicit keys are currently supported only for instance-scoped
provider clients. Gemini multi-key ingestion is rejected while the current
Gemini SDK wrapper uses process-global configuration.

An authentication, permission, or fatal quota failure from any slot aborts
the complete run. Cases are not reassigned to another slot and failed keys
are not retired while other keys continue. Transient provider failures retain
the normal request and case retry policy.

API keys are used only to construct provider clients. They are not written to
manifests, prompt caches, failed-response artifacts, summaries, note names, or
logs. Changing key count, workers per slot, or total concurrency does not
invalidate caches or resume compatibility. Semantic changes—including model,
rendering mode, pipeline version, and extraction prompt hashes—continue to
invalidate incompatible resumes.

## Package ownership

```text
benchmarking/
    Evaluation profiles and compatibility exports for shared benchmark
    contracts.

evaluation/
    Retrieval and answer evaluation, metrics, serialization, provenance,
    note indexing, answer generation, and retriever adapters.

ingestion_quality.py and related analyzers
    Read-only evaluation of artifacts produced by ingestion runs.
```

Benchmark data contracts and adapters live in `src/benchmarks/`. Generic
ingestion orchestration lives in `src/ingestion/`, and the command that wires
benchmarks to concrete ingestion methods is
`src/commands/ingest_benchmark.py`.

## TagGraph extraction boundary

Ingestion and evaluation have separate responsibilities:

```text
src/ingestion/
    Runs normalized ingestion work and owns generic concurrency, retries,
    progress, output, work plans, and method contracts.

src/methods/tag_graph/ingestion/
    Implements TagGraph four-pass extraction, cache/resume compatibility,
    decision audits, storage, and method-owned metrics.

src/evaluations/
    Evaluates already-produced artifacts and does not implement ingestion.
```

Neither the neutral ingestion package nor the TagGraph method depends on
evaluation orchestration.

## Runtime registration

The ingestion command explicitly composes three independent concepts:

```text
adapter registry
    Dataset loading and relevance semantics.

benchmark capabilities
    Whether production ingestion and evaluation features are available.

benchmark ingestion profile
    Converts benchmark cases into neutral ingestion inputs and owns rendering
    modes and defaults.

ingestion method registry
    Resolves an explicitly registered method implementation.
```

Concrete method registration is isolated in the command composition root;
dataset adapters do not import method implementations. Generic provider
selection and client construction live in `src/llm/factory.py`.

Terminal output for the unified ingestion CLI is centralized in
`src/ingestion/terminal_output.py`. Runtime code emits semantic events through the
`IngestionOutput` protocol instead of writing directly to stdout or stderr.
Interactive multi-worker runs use a TTY dashboard; redirected output is
line-oriented and contains no ANSI control codes. Detailed per-case messages
continue to be written to each case's `ingestion.log`.

The unified ingestion CLI automatically loads the repository-root `.env`
without overriding variables already exported by the shell. OpenAI keys may
be written as `OPENAI_API_KEY_1`, `OPENAI_API_KEY_2`, and so on; numeric order
determines authentication-slot order. A singular `OPENAI_API_KEY` remains
supported. Repeated `--api-key` arguments take precedence over environment
keys when supplied explicitly.

OpenAI-compatible requests default to a 145-second client timeout. This is
slightly more than twice the longest successful request observed in the
August 2026 LongMemEval ingestion logs (71.775 seconds). Override it with
`--request-timeout SECONDS` when testing another endpoint. This timeout cannot
prevent a provider or gateway from disconnecting earlier.

The dashboard includes an overall line such as:

```text
Overall [████████████░░░░░░░░]  60.0% · Cases 241/500 · Sessions 9842/18120 · Turns 76391/139420
```

The percentage is exact turn progress over all selected cases. Session and
case counters advance when all work beneath that level has settled. Completed
turn identities are deduplicated across case retries, and a terminal case
failure settles its remaining turns so a completed run reaches 100%. The
dashboard preloads persisted turns from the deterministic note files before a
resumed run starts, so restarting does not reset visible progress. Later cache
callbacks remain idempotent. The overall bar intentionally has no ETA:
provider latency and validation retries make one unreliable.

On wide terminals, LongMemEval uses a fixed-column table with full field
names. Turn positions are relative to the current session:

```text
Worker     Case  Case ID   Session  Turn  Pass          API  Validate   Elapsed
    39   40/500  ec81a493     3/51  8/10  4/4 Prune     2/3       1/3     00:17
```

Worker state changes are recorded immediately and coalesced into at most one
dashboard redraw every 250 milliseconds. While an interactive multi-worker
run is active, elapsed pass timers and retry countdowns refresh every second.
If the complete table does not fit, rows fall back to the compact inline form,
then remove decorative spacing and optional pass words before using middle
ellipsis. Attempt counters and elapsed time at the end are preserved. The
dashboard also fits itself to the terminal height, keeps active workers
visible, and summarizes hidden worker rows instead of letting an oversized
dashboard scroll during in-place redraws.

## Artifacts

- Ingestion writes one directory per selected benchmark case beneath the
  requested output root. Each case contains notes, `ontology.md`,
  `ingestion_manifest.json`, and `ingestion.log`.
- `ingestion.log` records every live provider request as a paired lifecycle:
  `[LLM REQUEST START]` followed by either `[LLM REQUEST RESULT]` or
  `[LLM REQUEST ERROR]`. Entries identify the case, turn, pass, mapping batch,
  provider and validation attempt, elapsed seconds, retry decision, and token
  counts when the provider returns them. Prompt and response bodies are not
  written to these lifecycle entries.
- Exhausted case attempts append a `[CASE DEFERRED]`, `[CASE TERMINAL]`, or
  `[RUN FATAL]` record with the error type and
  message to the same log.
- Prompt-cache JSON and failed-response text artifacts live in the same case
  directory because their lifecycle is tied to that ingestion run.
- Evaluation writes CSV and optional JSON to the CLI-provided output paths.
- Versioned raw research outputs live in
  `artifacts/evaluation_results/raw/`.
- Curated comparison tables live in
  `artifacts/evaluation_results/summaries/`.

The raw result files currently remain tracked as research evidence. New
generated results must never be written beneath `src/`.

## Ingestion retries and failures

Ingestion has four distinct recovery layers:

1. Provider request retries (`--provider-attempts`) handle transient provider
   and connection failures within `IngestionStageRunner`.
2. Stage validation retries (`--validation-attempts`) request a new response
   when one extraction pass returns malformed or structurally invalid output.
3. Immediate whole-case retries (`--case-attempts`) are bounded attempts made
   by `run_case_with_retry`.
4. Deferred retry rounds are enabled by
   `--retry-failed-cases-until-complete`. After the current round finishes,
   eligible failed cases wait for an independent cooldown and run again, up
   to the configured per-case deferred retry cap.

Concept extraction may use its explicit soft-final policy. Mapping (Pass 3)
and pruning/canonicalization (Pass 4) are strict on every attempt: mapping must
cover every candidate exactly once, and pruning must return at least one valid
tag without expanding the proposed mappings.

Without deferred mode, ingestion retains its single-round behavior, including
the fatal run-scoped structural-failure threshold. With deferred mode,
structural failures remain counted but do not trip that threshold. Successful
cases leave the pending set, so later rounds run only eligible failed cases.
Cases retain their original dataset index and total, and completed interactions
are reused through the existing resume behavior.

### Deferred retry mode

```bash
python -m src.commands.ingest_benchmark \
  --benchmark longmemeval \
  --dataset benchmark/longmemeval/longmemeval_s_cleaned.json \
  --output-root data/four_pass_ingestion/longmemeval/longmemeval_s_cleaned/tag_graph/openai/qwen3-small \
  --provider openai \
  --model qwen3-small \
  --workers 8 \
  --ingestion-mode four-pass \
  --provider-attempts 3 \
  --validation-attempts 3 \
  --case-attempts 3 \
  --retry-failed-cases-until-complete \
  --deferred-initial-wait 120 \
  --deferred-backoff-multiplier 2 \
  --deferred-max-wait 600 \
  --deferred-max-attempts 3
```

Each case has its own cooldown. Its default progression is 120, 240, then 480
seconds, after which the default three-retry budget is exhausted. The maximum
wait remains 600 seconds when a larger retry budget is configured. Retry counts
are persisted in `_deferred_retry_state.json` under the model output root, so a
pod restart does not reset the cap. Workers and their provider clients are
released while the scheduler waits; deferred cases may be handled by any
available worker. Interactive dashboards show the deferred-case count and
cooldown countdown in the heading. Retryable case errors are not printed as
persistent lines above the dashboard; their details remain in each case's
`ingestion.log`. Terminal case failures and fatal run errors remain visible.

| Failure type | Behavior |
| --- | --- |
| Rate limit, timeout, connection, or service unavailable | Deferred |
| Structural response exhaustion | Deferred |
| Deterministic local or case error | Terminal case |
| Authentication, permissions, or invalid configuration | Fatal run |
| `Ctrl+C` | Immediate interruption |

Deferred retries are unlimited. A prolonged provider outage can therefore
leave the command active indefinitely; monitor the round logs and interrupt it
when appropriate. Interruption does not serialize the in-memory deferred
queue, but persisted notes and manifests remain the source of truth on
restart. Already completed interactions are skipped, and partial cases resume
without duplicating notes.

The final summary reports `deferred_rounds_completed`,
`deferred_case_attempts`, `unique_cases_deferred`,
`terminal_case_failures`, `structural_failures_total`, and
`structural_failures_by_stage`.

## Utilities

Raw-session Markdown export is a repository tool rather than evaluation
runtime code:

```bash
python -m tools.longmemeval.export_markdown --help
```

This exporter writes beneath
`data/four_pass_ingestion/longmemeval/<dataset>/basic`. See the repository
setup instructions in the project root README before generating data.
