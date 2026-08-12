# Nautilus LoCoMo ingestion stall analysis

- Analysis date: 2026-08-11 America/Los_Angeles
- Dataset snapshot: `data/four_pass_ingestion`, latest commit `14e3622a8` at
  2026-08-12 01:09:20 UTC
- Scope: the stopped Nautilus run for `gemma`, `qwen3-small`, and `gpt-oss`

## Executive summary

The run was not primarily stuck on Nautilus CPU, provider latency, email,
checkpointing, or a dead process. It was repeatedly reaching the same
interactions, receiving successful model responses, and rejecting those
responses in local structural validation.

The immediate cause is the combination of two behaviors:

1. Several Gemma and Qwen responses repeatedly violate a strict TagGraph
   output contract. Five failures use the reserved `preference/...` namespace
   for candidates whose recorded type is not `preference`; one Gemma failure
   emits duplicate JSON object keys and therefore loses a candidate during
   parsing.
2. Every exhausted `StructuralResponseError` is classified as defer-and-retry,
   and deferred retries have no attempt or no-progress limit. The case is
   replayed after an exponential backoff that tops out at 600 seconds. The
   replay scans all already-cached turns, reaches the same failing turn, makes
   three more calls with the same prompt, saves three more failure artifacts,
   and defers again forever.

The strongest evidence is the model comparison:

| Model | Produced interactions | Expected | Completion | Completed cases |
| --- | ---: | ---: | ---: | ---: |
| `gpt-oss` | 5,882 | 5,882 | 100.00% | 10/10 |
| `qwen3-small` | 5,878 | 5,882 | 99.93% | 9/10 |
| `gemma` | 3,795 | 5,882 | 64.52% | 5/10 |

The recommended production model under the current contract is therefore
`gpt-oss`. Qwen is nearly complete and should be resumable after one targeted
compatibility fix. Gemma should not be restarted unchanged: it will return to
the same five poison turns.

The first engineering priority is to make deterministic failures finite and
visible. The second is to add a corrective validation-retry path for the two
observed contract mismatches. Artifact retention, progress reporting, exact
resume, and checkpointing should then be tightened so a future failure is
cheap and obvious rather than generating days of repeated calls and commits.

## What is present in the pulled data

The expected interaction counts were read from the LoCoMo adapter input. The
produced count is the number of note Markdown files in each case, excluding
the case-level `ontology.md` file.

| Case | Expected | Gemma | Qwen | GPT-OSS |
| --- | ---: | ---: | ---: | ---: |
| `conv-26` | 419 | 145 | 419 | 419 |
| `conv-30` | 369 | 369 | 369 | 369 |
| `conv-41` | 663 | 663 | 663 | 663 |
| `conv-42` | 629 | 288 | 625 | 629 |
| `conv-43` | 680 | 135 | 680 | 680 |
| `conv-44` | 675 | 117 | 675 | 675 |
| `conv-47` | 689 | 689 | 689 | 689 |
| `conv-48` | 681 | 312 | 681 | 681 |
| `conv-49` | 509 | 509 | 509 | 509 |
| `conv-50` | 568 | 568 | 568 | 568 |
| **Total** | **5,882** | **3,795** | **5,878** | **5,882** |

The incomplete portions are therefore sharply localized:

- Qwen is missing only four interactions at the end of `conv-42`.
- Gemma is missing 2,087 interactions across `conv-26`, `conv-42`, `conv-43`,
  `conv-44`, and `conv-48`.
- GPT-OSS output is complete. Its existing failed-response artifacts are from
  validation attempts that subsequently recovered; there are no deferred case
  failures in its logs.

## The exact poison turns

| Model/case | Last blocker | Pass | Final repeated error | Deferred events | Failed-response files |
| --- | --- | --- | --- | ---: | ---: |
| Gemma `conv-26` | `D8:11` | Pass 4 | candidate `u7` not assigned exactly once | 470 | 1,411 |
| Gemma `conv-42` | `D15:2` | Pass 3 | reserved preference prefix on `u6` | 459 | 1,377 |
| Gemma `conv-43` | `D7:4` | Pass 3 | reserved preference prefix on `u4` | 468 | 1,404 |
| Gemma `conv-44` | `D5:7` | Pass 3 | reserved preference prefix on `u4` | 463 | 1,389 |
| Gemma `conv-48` | `D15:1` | Pass 3 | reserved preference prefix on `u6` | 461 | 1,387 |
| Qwen `conv-42` | `D29:12` | Pass 3 | reserved preference prefix on `u3` | 403 | 1,217 |

The failed-file totals can exceed three times the final deferred count because
some cases encountered earlier poison responses before settling on the last
one shown above.

### Pass 3 preference-prefix mismatch

The Qwen failure is representative. The raw response maps `u3` to:

```json
{
  "candidate_id": "u3",
  "tag": "preference/joanna_likes_food"
}
```

The response is valid JSON and is semantically understandable, but the Pass 3
contract reserves `preference/...` for a later Python-generated retrieval
mirror. The Pass 3 prompt asks the model to return an ordinary semantic tag,
such as `food/liked_food`, while preserving the candidate's supplied type and
category. `validate_mapping_response_generator()` rejects the reserved prefix
when the originating candidate's type is not exactly `preference`.

This is more than a formatting typo. The natural-language content often sounds
like a preference even though the earlier extraction pass typed the candidate
as something else. Gemma and Qwen are choosing a plausible semantic namespace
that conflicts with the pipeline's type-based namespace policy. Repeating the
same instruction at higher temperature does not resolve that policy mismatch
reliably.

### Pass 4 duplicate JSON keys

The Gemma `conv-26` response contains this shape:

```json
{
  "mappings": {
    "jewelry/necklace/symbolism": ["u7"],
    "jewelry/necklace/symbolism": ["u9"]
  }
}
```

JSON object keys are supposed to be unique, but ordinary JSON decoding keeps
only the last value. By the time Pass 4 validation runs, `u7` has disappeared,
so the validator correctly reports that it was not assigned. This response was
returned repeatedly. For the final poison cache identity there were 1,411 raw
responses and only one unique payload.

The current Pass 4 prompt explicitly asks for a tag-keyed object. That shape
cannot represent two independently emitted groups with the same tag safely.
The validator already supports a list representation, so the canonical model
output should be changed to a list of objects such as:

```json
{
  "mappings": [
    {"tag": "jewelry/necklace/symbolism", "candidate_ids": ["u7", "u9"]}
  ]
}
```

For legacy object-form responses, parsing should detect duplicate keys before
they are discarded, or the object form should be rejected with targeted repair
instructions.

## Why the retry loop never converged

The relevant execution path is:

1. `src/methods/tag_graph/ingestion/stage_runner.py` sends a prompt and validates
   the parsed response.
2. On a structural failure it saves the raw response, increases temperature by
   0.3, doubles the output-token allowance, waits briefly, and calls the model
   again. It does **not** add the validation error or the invalid response to a
   corrective prompt; `prompt` is unchanged across the three attempts.
3. After `--validation-attempts 3` is exhausted, the stage raises
   `StructuralResponseError`.
4. `StructuralResponseError` is an alias of `IngestionResponseError`, which is
   a `ValueError`. `src/evaluations/ingestion/retry.py` therefore correctly
   treats it as non-transient for the immediate whole-case retry governed by
   `--case-attempts`.
5. Independently, `src/evaluations/ingestion/failure_policy.py` maps every
   `StructuralResponseError` to `DEFER_CASE`.
6. `src/evaluations/ingestion/deferred_runtime.py` requeues deferred cases after
   120, 240, 480, then at most 600 seconds. There is no maximum attempt count,
   identical-error threshold, or no-progress deadline.
7. The case runner starts the case again. Existing notes and cache entries are
   reused, but it still iterates and logs the cached prefix before reaching the
   same unresolved interaction.

The distinction between immediate and deferred retry is the central bug. The
CLI values `--case-attempts 3` and `--validation-attempts 3` look bounded, but
`--retry-failed-cases-until-complete` opens a separate unlimited loop after
those limits are exhausted.

The logs show the steady state clearly. Qwen `conv-42` scans 625 cached
interactions, makes three Pass 3 calls at `D29:12`, and defers approximately
every ten minutes. The last cycle returned successful API responses in 4.826,
49.066, and 4.562 seconds; all three were rejected locally for the same `u3`
preference prefix. Gemma's last poison cycles generally returned in roughly
4–10 seconds before the same local rejections.

## This was not mainly an API or timeout problem

Across Gemma's 16,448 logged request starts, the logs contain only eight API
errors: seven 120-second timeouts and one 503 `no healthy upstream`. Qwen and
GPT-OSS logs contain no recorded API errors. Those events deserve ordinary
provider retry handling, but they do not explain several hundred repetitions
at exactly the same turns.

The timeout should therefore not be the first tuning target. A shorter timeout
might save time on a rare provider stall, but it would not make any of the six
poison turns pass validation. The present 120-second value can remain until
separate provider-latency metrics justify changing it.

## Cost of the current behavior

The stopped snapshot contains:

| Model | LLM request starts | Deferred events | Run sections | Failed-response files | Log bytes |
| --- | ---: | ---: | ---: | ---: | ---: |
| Gemma | 16,448 | 2,344 | 2,360 | 7,047 | 23,430,541 |
| Qwen | 18,257 | 482 | 501 | 1,489 | 15,590,485 |
| GPT-OSS | 18,443 | 0 | 20 | 270 | 8,651,309 |
| **Total** | **53,148** | **2,826** | **2,881** | **8,806** | **47,672,335** |

There are also 473 extraction diagnostic JSON files. The dataset checkout has
about 68,934 working-tree files, occupies 373 MB, and has a 57 MB `.git`
directory. The raw failed responses themselves are only a few megabytes; the
larger problem is the number of unique timestamped files, repeated append-only
logs, and the Git history created by checkpointing them.

`IngestionArtifactWriter.save_failed_response()` includes `time_ns()` in every
filename. Even a byte-identical response is therefore saved and committed as a
new file forever. The six final poison responses had very low diversity:

- Gemma `conv-26`: 1 unique payload among 1,411 final-poison files.
- Gemma `conv-42`: 4 unique payloads among 1,377.
- Gemma `conv-43`: 5 unique payloads among 1,404.
- Gemma `conv-44`: 32 unique payloads among 1,389.
- Gemma `conv-48`: 10 unique payloads among 1,341 files matching the final
  poison cache identity.
- Qwen `conv-42`: 8 unique payloads among 462 files matching the final poison
  cache identity.

Increasing temperature and token allowance was therefore producing little or
no useful variation. In at least one final cycle, all three responses were
byte-identical despite temperatures 0.0, 0.3, and 0.6 and successively larger
token ceilings.

## Why the hourly email looked stuck

`deploy/nautilus/ingestion/multi-model-runner.sh` currently reports:

- process state;
- completed cases;
- started-case manifests;
- Markdown-note count;
- failed-artifact count; and
- terminal/fatal record count.

That dashboard reflects symptoms but misses the best stall indicators. A
deferred structural error is neither terminal nor fatal, so that column can
remain zero indefinitely. Case completion is also coarse: Qwen remains at
9/10 even though it is 99.93% complete, while Gemma remains at 5/10 over a wide
range of interaction progress. The only changing number may be
`FAILED-ARTIFACTS`, which does not say why it is growing.

The report should add these fields per model:

- completed interactions / expected interactions and percentage;
- UTC time of the last newly written canonical note;
- no-progress duration;
- current case, turn, and pass;
- total deferred attempts and attempts for the current case;
- normalized error fingerprint and its consecutive count;
- API/provider errors separate from structural/validator errors; and
- last successful checkpoint commit.

After three identical structural deferrals or a configurable no-progress
period, the hourly message should change from routine `PROGRESS` to a clear
`STALLED` warning. If configured, the runner should settle that case as a
reported terminal failure rather than continuing to spend calls.

## Checkpoint and Hugging Face history

The pulled dataset history contains 6,688 ingestion checkpoint commits dated
from August 8 onward. Of those, 6,148 are `(part N)` commits produced when the
previous Hugging Face folder uploader split logical snapshots into many Git
commits.

| History category | Commit count |
| --- | ---: |
| Periodic Gemma | 4,790 |
| Periodic Qwen | 995 |
| Periodic GPT-OSS | 788 |
| Final Gemma | 30 |
| Final Qwen | 28 |
| Final GPT-OSS | 57 |
| **Total** | **6,688** |

Those commit counts represent roughly 540 logical upload timestamps, not 6,688
meaningful progress checkpoints. Repeated failure files made every periodic
snapshot non-empty, and the folder uploader multiplied snapshots into part
commits.

Source commit `07611c7` now standardizes the Nautilus data location as one
ordinary Git checkout at `/state/four_pass_ingestion`, matching the local
`data/four_pass_ingestion` layout. That is the correct direction, but the
stopped run was not relaunched on this source; its existing `(part N)` history
is evidence from the previous uploader, not proof that the new Git checkpoint
code has the same splitter behavior.

There are still two improvements to make in the new code:

1. Each model runner starts its own 15-minute checkpoint loop, even though all
   three share one Git checkout and lock. Move checkpoint ownership to the
   multi-model supervisor so there is one timer and at most one commit/push per
   interval.
2. `repository-sync.sh` uses `git add -A` for the whole checkout while labeling
   the commit with one model's scope. A model's checkpoint can therefore commit
   concurrent changes from the other models. Either make the supervisor commit
   the whole run with a `locomo/multi` scope, or stage only an explicitly owned
   path.

Also skip a checkpoint when no canonical progress or meaningful aggregate
diagnostic changed. Failure counters can be checkpointed, but thousands of raw
duplicates should not be. A 30–60 minute interval is adequate once final push
and PVC persistence are reliable; the current 15-minute interval is not the
root problem but magnifies artifact churn.

The local pulled checkout is clean. `git count-objects` reports one 408 KB
temporary garbage pack. That is minor clone hygiene and not related to the run
stall; it can be pruned later by normal Git maintenance rather than as part of
the ingestion fix.

## Recommended changes, in priority order

### P0: make deferred structural failures finite

Change `src/evaluations/ingestion/deferred_runtime.py` and its CLI/config wiring
to support at least:

- `deferred_max_attempts_per_case`;
- `max_identical_failure_fingerprint`;
- `max_no_progress_seconds`; and
- a terminal outcome that preserves the case ID, turn/pass context, last raw
  response path, and normalized error.

A practical initial policy is three deferred rounds for the same normalized
structural error, or 30 minutes without a new canonical note, whichever occurs
first. Transient provider failures can have a different, larger policy.

Do not classify every `StructuralResponseError` identically. Parse truncation,
temporary malformed JSON, and a repeated semantic-policy rejection have
different recovery probabilities. At minimum, change
`src/evaluations/ingestion/failure_policy.py` so a repeated structural
fingerprint becomes `TERMINAL_CASE` after the configured cap.

Persist the deferred counter and last fingerprint in the case output. Otherwise
restarting the pod resets the safety limit and recreates the infinite loop.

### P0: give validation retries corrective information

In `src/methods/tag_graph/ingestion/stage_runner.py`, the second and third
validation attempts should not resend an unchanged prompt. Build a bounded
repair prompt that includes:

- the original output contract;
- the previous invalid response;
- the exact validator error;
- the affected candidate IDs; and
- an instruction to return only corrected JSON with exact coverage.

Use a separate cache identity for a repair prompt. Keep the original invalid
response as diagnostic evidence, but do not put invalid output into the
canonical response cache.

This is likely sufficient for Qwen's remaining four interactions and may
recover most Gemma Pass 3 failures. It should still be bounded by the P0 retry
limit.

### P0: fix the two observed contract incompatibilities

For Pass 3 in `src/methods/tag_graph/ingestion/validation.py` and
`prompts.py`:

1. Keep the rule that Python, not the model, creates reserved preference mirror
   tags.
2. When a non-preference candidate receives `preference/...`, issue a targeted
   repair that asks for an ordinary semantic parent and names the invalid ID.
3. Do not blindly strip `preference/`. For example,
   `preference/joanna_likes_food` would become the one-segment
   `joanna_likes_food`, which is not necessarily a valid or useful ontology
   path. If deterministic normalization is added, it must choose a validated
   ordinary parent using candidate type/content and record that correction.
4. Add diagnostics for disagreement between extracted candidate type and
   preference-like content. If that disagreement is common, repair the Pass 1
   type or introduce an explicit semantic flag instead of relying on the model
   to infer the namespace policy.

For Pass 4:

1. Change the canonical output schema in `prompts.py` from a tag-keyed object to
   a list of `{tag, candidate_ids}` objects.
2. Merge repeated tags deterministically after list parsing.
3. Detect duplicate keys in legacy object-form JSON before normal dictionary
   decoding, or reject legacy object form and request a list repair.
4. Add the Gemma `u7`/`u9` response as a regression fixture.

### P0: run a model-contract canary before a full benchmark

Before scheduling all ten cases, run a small representative canary that covers
Pass 3 preference-like content and Pass 4 consolidation. A model should not be
promoted to the full run if it repeats one structural fingerprint across the
canary's repair attempts.

GPT-OSS has already demonstrated compatibility with this snapshot. Qwen needs
the Pass 3 repair path. Gemma needs both Pass 3 and Pass 4 coverage before it is
worth resuming at scale.

### P1: resume directly at unresolved work

The current cache avoids repeating successful API calls, but the case runner
still walks and logs every cached interaction on each deferred replay. Improve
`src/evaluations/ingestion/runner.py` and the resume-progress/work-plan layer so
a deferred case can seek directly to its first unresolved interaction.

At minimum, suppress one-line-per-cached-turn logging during a deferred replay
and write a single summary such as `skipped 625 completed interactions; resume
at D29:12`. This would make logs smaller and make the poison turn visible.

### P1: bound and deduplicate diagnostic artifacts

Change `src/evaluations/ingestion/artifacts.py` to key failures by a content
hash plus stage/error fingerprint instead of always by `time_ns()`. Retain, for
example:

- the first raw response for a fingerprint;
- the most recent distinct raw response;
- at most a small configurable number of variants; and
- an aggregate JSON record containing count, first/last timestamps, case,
  turn, pass, model, and error.

This retains useful debugging evidence without creating thousands of identical
files. Canonical notes, manifests, aggregate diagnostics, and final logs belong
in the dataset repository; high-volume raw retry artifacts could instead stay
on the PVC or in a separately retained debug bundle.

### P1: make progress and email measure forward movement

Update `deploy/nautilus/ingestion/multi-model-runner.sh` to compute interaction
progress from the deterministic work plan/note identities rather than only
parsing case-completion text. Add the stall fields listed earlier and send a
distinct warning on threshold crossing. Avoid sending the same warning every
hour unless the state or duration materially changes.

The natural-completion and error emails should include:

- per-model completed/expected interactions;
- terminal case IDs and reasons;
- whether all requested cases completed;
- last pushed data commit; and
- a concise location for retained diagnostics.

### P1: consolidate checkpoint ownership

Keep the new nested dataset checkout, but run one checkpoint loop in the
supervisor. Only commit when relevant tracked state changed. Prefer one
meaningful commit per interval and one final commit, with a message that
describes the whole multi-model snapshot.

Raw logs and diagnostics should be aggregated before committing. Plain Git
removes the old folder-uploader split behavior, but it does not make unbounded
file creation safe.

### P2: tune concurrency and timeouts only after correctness

The manifest's `WORKERS=1` is per resolved API key. With three model processes,
actual potential concurrency is:

```text
3 models × WORKERS × number of resolved API-key slots
```

It is also capped by the number of runnable cases per model. Once GPT-OSS
finished and Qwen had only one incomplete case, most workers were naturally
idle. CPU allocation was not the limiting factor. Concurrency can later be
tuned for provider quotas and cost, but increasing it cannot fix deterministic
validation failures.

## Safe resume plan

Do not discard the pulled data. The canonical notes and cache are valuable and
allow a fixed runner to continue rather than repeat completed model calls.

1. Preserve the current dataset commit as the recovery point.
2. Implement and test the P0 retry cap, corrective prompt, Pass 3 repair, and
   Pass 4 list schema.
3. Replay the six saved final poison responses through validators as local
   regression tests. No provider calls are needed for this step.
4. Run a small provider canary for Gemma and Qwen using the exact poison-turn
   prompt shapes.
5. Resume Qwen first. It should reuse 5,878 notes and attempt only the four
   missing `conv-42` interactions.
6. Resume Gemma only if both canaries pass. It should reuse 3,795 notes and
   continue the five incomplete cases.
7. Leave GPT-OSS output untouched; verify it rather than rerunning it.
8. Use one supervisor-owned checkpoint loop and watch interaction-level
   progress, not just case count.

If the exact-seek resume work is not ready, the existing cache-based replay is
functionally acceptable for one bounded recovery run. The retry cap must be in
place first so a remaining incompatibility terminates with a useful report.

## Suggested regression and acceptance tests

Add unit tests covering:

- non-preference candidate plus `preference/...` Pass 3 output;
- preference candidate mapped to an ordinary semantic tag;
- Pass 4 duplicate tags in list form, merged without losing candidate IDs;
- legacy Pass 4 duplicate object keys, detected before data loss;
- an unchanged prompt versus a repair prompt containing validator feedback;
- structural fingerprint normalization;
- terminal transition after the configured identical-failure limit;
- persisted deferred state across process restart;
- content-addressed artifact deduplication; and
- a successful transient provider retry that does not consume the structural
  failure budget.

Acceptance criteria for the next Nautilus run:

- no case can retry one structural fingerprint indefinitely;
- an unchanged canonical-note count produces a `STALLED` alert within the
  configured window;
- Qwen reaches 5,882/5,882 or terminates with a bounded, explicit case error;
- Gemma either progresses past all five listed poison turns or settles them
  explicitly without continued calls;
- failed artifacts remain bounded per fingerprint;
- at most one periodic dataset commit is created per configured interval; and
- the final email reports exact interaction completion and the final pushed
  commit.

## Bottom line

The data is not corrupt as a whole, and most completed work is reusable. The
run appeared frozen because deterministic validator failures were routed into
an unlimited deferred scheduler. Gemma and Qwen kept returning fast, plausible
but contract-incompatible responses; the runner kept retrying them without
telling the model what to correct. Fixing the retry boundary and repair
protocol will have much more impact than changing pod CPU, worker count, or
request timeout.
