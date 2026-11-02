# Run benchmark ingestion on NRP Nautilus

This directory deploys a CPU-only Kubernetes Job that sends four-pass ingestion
requests to an existing OpenAI-compatible endpoint. The checked-in deployment
runs the 500-case `longmemeval_s_cleaned` dataset followed by all 250 `atant`
stories—the core split and stress rounds 2 through 5—for `gpt-oss`, `gemma`,
and `qwen3-small`. The oracle workload is
intentionally excluded because it is operated separately.

The runtime has four boundaries. Environment-independent files live in
[`deploy/ingestion`](../README.md); this directory contains only
the Nautilus adapter and operations material.

1. `deployment.yaml` supplies Kubernetes infrastructure and Secrets.
2. `entrypoint.sh` delegates to the shared portable `launch.sh`.
3. `deploy/ingestion/run_matrix.py` expands `RUN_CONFIG_PATH`, schedules workers, checkpoints
   output, and sends aggregate email.
4. Each shared `run_ingestion.py` process calls the Python ingestion API for exactly
   one benchmark/model pair and atomically publishes structured status JSON.

The supervisor never infers progress from logs or from old output directories.
Logs are for people; status JSON is for automation; process exit codes determine
success or failure.

For a compact, job-invariant command reference for launching and monitoring,
see [`OPERATOR_RUNBOOK.md`](OPERATOR_RUNBOOK.md). It derives the namespace and
Job name from `deployment.yaml` and marks every value that must be supplied for
a particular launch.

Run commands from the source repository root unless a step says otherwise.

## Files

| File | Responsibility | Normally edited? |
| --- | --- | --- |
| `README.md` | This operator runbook | No |
| `OPERATOR_RUNBOOK.md` | Copy-paste, job-invariant launch and monitoring commands | No |
| `deployment.yaml` | Job, image, source revisions, Secrets, PVC, and resources | Before deployment |
| `../run-config*.yaml` | Portable benchmarks, models, limits, retries, concurrency, output, and intervals | Before a run |
| `entrypoint.sh` | Thin Nautilus wrapper for the portable launcher | Rarely |
| `../launch.sh` | Shared workstation/server/Nautilus bootstrap | Rarely |
| `../*.py` | Shared matrix, worker, status, email, and publication runtime | Rarely |
| `../repository-sync.sh` | Shared serialized Hugging Face Git lifecycle | No |
| `checkpoint_watchdog.py` | Temporary long-deadline uploader for an already-running older supervisor | No |
| `../send_email.py` | SMTP progress/final notifications | No |
| `secret.example.yaml` | Credential template without usable secrets | Copy, never fill in-place |
| `secret.yaml` | Local real provider/SMTP Secret, ignored by Git | Yes; never commit |

The former Bash model supervisor and CLI-output parser have been retired. Python
now owns YAML parsing, scheduling, result aggregation, and email composition.

## Requirements

### Local operator

- `kubectl` configured for the intended Nautilus cluster and namespace.
- Permission to manage Jobs and Secrets and to read Pods, logs, and events.
- A clean source revision committed and pushed to `SOURCE_REVISION`.
- Python 3.11 with PyYAML when running the local config/test commands.

Check access:

```bash
kubectl config current-context
kubectl auth can-i create jobs.batch -n ecepxie
kubectl auth can-i delete jobs.batch -n ecepxie
kubectl auth can-i create secrets -n ecepxie
kubectl auth can-i get pods -n ecepxie
kubectl auth can-i get pods/log -n ecepxie
```

### Cluster and external services

- Namespace `ecepxie` (or an intentionally substituted namespace).
- Bound PVC `ysc-storage-claim` mounted at `/state`.
- Egress to GitHub and selected benchmark Git hosts, PyPI, Debian mirrors, the model endpoint,
  Hugging Face, and SMTP.
- A writable Hugging Face dataset repository.
- Usable endpoint API-key slots for every slot selected by the checked-in matrix.
- SMTP delivery when `run.email_required: true`.

```bash
kubectl get namespace ecepxie
kubectl -n ecepxie get pvc ysc-storage-claim
```

The checked-in Job requests 3 CPU and 12 GiB, with limits of 3.6 CPU and
14 GiB. The additional memory accommodates three concurrent parses of the
265 MiB LongMemEval-S JSON dataset. It does not request a GPU because the
models are hosted elsewhere.

## Configuration boundaries

### Infrastructure fields in `deployment.yaml`

Review these fields before deploying:

| Field | Checked-in value | Meaning |
| --- | --- | --- |
| `metadata.namespace` | `ecepxie` | Target namespace |
| `metadata.name`, `JOB_NAME` | `tree-ingestion-v6` | Job identity |
| `SOURCE_REPOSITORY` | project GitHub URL | Source cloned into the Pod |
| `SOURCE_REVISION` | immutable v6 launch tag | Source revision pinned before each launch |
| `HF_DATASET_REPO` | `TGMR/four_pass_ingestion` | Destination dataset identifier |
| `DATA_REPO_URL` | matching Hugging Face URL | Destination Git remote |
| `DATA_REPO_BRANCH` | `four-pass-v6` | Clean branch receiving v6 checkpoints |
| `DATA_REPO_PUBLICATION_LAYOUT` | `split_archives_v1` | Keep full working data locally; publish a filtered notes/manifests projection |
| `DATA_REPO_ARTIFACTS_BRANCH` | `four-pass-v6-artifacts` | Checksummed, restorable Git LFS archives of auxiliary data |
| `DATA_REPO_PUBLISH_ARTIFACTS` | `true` | When `false`, periodic/final checkpoints publish primary paper outputs while compact auxiliary bundles remain durable on the PVC for a later archive pass |
| `DATA_REPO_ROOT` | `/state/four_pass_ingestion-v6` | Separate stable resumable v6 output checkout |
| `DATA_REPO_PRIMARY_PREFIX` | empty | Optional internal worktree prefix removed from primary publication paths |
| `RUN_CONFIG_PATH` | shared config under `deploy/ingestion` | Declarative experiment config |
| `DATA_REPO_LOCK_FILE` | `/state/.four-pass-ingestion-v6.lock` | Separate dataset-checkout lock |
| `INGESTION_RUNS_ROOT` | `/state/ingestion-runs-v6` | Separate per-launch operational state |
| `API_URL` | empty | Empty uses the repository default endpoint |
| `claimName` | `ysc-storage-claim` | Existing PVC |

Keep `MIGRATE_LEGACY_UPLOAD_ROOTS=false`. Historical output remains preserved
on its existing dataset branches; it must not be copied into the clean
`four-pass-v6` branch.

### Experiment fields in the selected run config

`run` controls orchestration:

| Field | Meaning |
| --- | --- |
| `output_relative_base` | Optional safe prefix inside `DATA_REPO_ROOT` |
| `max_parallel_runs` | Global maximum model-task processes; the checked-in configuration uses `3` so the selected models run together |
| `max_total_provider_workers` | Optional weighted cap; `null` disables this additional cap |
| `benchmark_execution` | Must be `per_model_sequential`; each model runs benchmarks in selection order without waiting for other models |
| `continue_after_benchmark_failure` | Whether unaffected models continue; later work for the failed model is marked `not_run` |
| `checkpoint_interval_seconds` | Hugging Face commit/push interval |
| `progress_email_interval_seconds` | Aggregate progress-email interval |
| `email_required` | Any progress/final email failure makes the final Job fail |

`selection` is the only block changed to choose the current experiment:

```yaml
selection:
  benchmarks:
    - name: longmemeval_s_cleaned
      limit: 500
    - name: atant
      limit: 250
  models:
    - gpt-oss
    - gemma
    - qwen3-small
```

Benchmark limits belong to the selection because they may vary per run. The
supervisor rejects duplicate selections and names absent from their catalogs.

Every `benchmark_catalog` entry defines:

- a catalog key used as its benchmark name;
- an optional `adapter` when multiple dataset variants share one ingestion adapter;
- `source.type: git` or `source.type: huggingface`;
- a Git repository URL or Hugging Face dataset repository ID;
- a revision field, replaced with a full pinned 40-character commit before selection;
- a safe, unique repository-relative checkout path;
- a safe dataset path relative to that checkout; and
- a safe output subtree.

All catalog entries are structurally validated, but only selected benchmarks
must contain deployable repository/revision values and are fetched.
`prepare_benchmarks.py` verifies and checks out Git sources or downloads only
the selected file from a Hugging Face dataset repository, always at the pinned
revision, then confirms the dataset exists. The task receives the combined
checkout-plus-dataset path.

Every `provider_catalog` entry defines the nonempty, ascending API-key slot pool
available to that provider. Every `model_catalog` entry defines:

- a catalog key used as its endpoint model name;
- the `provider` adapter;
- a nonempty, ascending subset of that provider's `api_key_slots`;
- `workers_per_key`, the number of ingestion workers assigned to each selected
  authentication key;
- a `request_limiter` with initial/max request counts and an aggregate-context
  token budget; and
- a positive `context_limit`; and
- a positive `output_limit`.

`ingestion` controls the Python ingestion API:

| Field | Checked-in value | Meaning |
| --- | ---: | --- |
| `mode` | `four-pass` | Required ingestion mode |
| `provider_attempts` | 3 | Provider/transport attempts |
| `validation_attempts` | 3 | Structured-response regeneration attempts |
| `case_attempts` | 3 | Immediate whole-case attempts |
| `deferred_max_attempts` | `null` | Deferred retries before terminal failure; `null` retries recoverable cases until stopped |
| `request_timeout_seconds` | 120 | Timeout for one provider request |
| `retry_failed_cases_until_complete` | true | Enable deferred case retries |

The supervisor expands only the selected benchmark/model Cartesian product.
The checked-in selection resolves to:

```text
locomo × gpt-oss     -> locomo/locomo10/tag_graph/openai/gpt-oss
locomo × gemma       -> locomo/locomo10/tag_graph/openai/gemma
locomo × qwen3-small -> locomo/locomo10/tag_graph/openai/qwen3-small
```

The deployed fast-model configuration runs Gemma and Qwen3-small concurrently;
GPT-OSS is intentionally isolated in its own later continuation. Gemma retains
its eight-worker ceiling. Qwen uses a controlled twelve-worker ceiling for this
launch. For multiple benchmarks, each model runs its selected tasks in order,
while different models may overlap across benchmarks.

GPT's growth does not wait for Gemma or Qwen to finish—the Nautilus limits are
per model. On the ten-case LoCoMo selection it can use at most ten case workers;
larger selections can use the full adaptive ceiling when their request contexts
fit the configured budget. The limiter converts UTF-8 prompt bytes with a
versioned, per-model `prompt_bytes_per_token` factor, adds a fixed
allowance for chat framing/special tokens, and still reserves the full requested
output. Qwen and GPT retain the byte-level upper bound; Gemma uses a calibration
validated against its provider-reported prompt-token history. It does not treat
successful latency as congestion: explicit
provider overloads halve the ceiling, while transport failures reduce it by one.
Both reductions are rate-limited to one per minute, so one failure burst cannot
collapse capacity. Eight successful requests raise the ceiling by one.

The checked-in `max_total_provider_workers: null` disables the additional
weighted cap. The fast-model configuration has a 20-worker peak (8 Gemma + 12
Qwen). Validation reports the uncapped worker peak with at most one task per
model; benchmark count never multiplies this estimate because a model runs only
one benchmark at a time.

With `continue_after_benchmark_failure: true`, unaffected models continue while
the failed model's later tasks receive explicit `not_run` status; any task
failure still makes the final Job nonzero. With `false`, already launched
siblings still finish, all unlaunched tasks receive `not_run`, and the Job
fails.

Paths must be relative and cannot contain `.` or `..`. Task output paths must
be unique. The YAML contains key slot numbers only, never credentials. Models
using the same provider may overlap; their per-model worker counts are the
concurrency boundary. The redacted resolved configuration records selected
benchmark definitions, including source revisions, and fully resolved tasks,
but not inactive catalog entries.

## Secrets to create

The Job expects three Kubernetes Secrets:

| Secret | Keys |
| --- | --- |
| `tree-ingestion-github` | `GITHUB_TOKEN` with source read access |
| `tree-ingestion-huggingface` | `HF_TOKEN` with dataset write access |
| `tree-ingestion-secrets` | Numbered provider keys and SMTP settings |

Create the source and Hugging Face Secrets without putting tokens in shell
history:

```bash
read -rsp 'GitHub token: ' GITHUB_TOKEN_VALUE; echo
kubectl -n ecepxie create secret generic tree-ingestion-github \
  --from-literal=GITHUB_TOKEN="$GITHUB_TOKEN_VALUE" \
  --dry-run=client -o yaml | kubectl apply -f -
unset GITHUB_TOKEN_VALUE

read -rsp 'Hugging Face token: ' HF_TOKEN_VALUE; echo
kubectl -n ecepxie create secret generic tree-ingestion-huggingface \
  --from-literal=HF_TOKEN="$HF_TOKEN_VALUE" \
  --dry-run=client -o yaml | kubectl apply -f -
unset HF_TOKEN_VALUE
```

Create the ignored provider/SMTP file:

```bash
cp deploy/ingestion/nautilus/secret.example.yaml \
  deploy/ingestion/nautilus/secret.yaml
git check-ignore -v deploy/ingestion/nautilus/secret.yaml
```

Fill the numbered Nautilus gateway slots referenced by the selected run
configuration. Each selected slot must be authorized for its assigned model.
The fast LongMemEval configuration currently selects slots 3--6; additional
configured slots remain available for other matrices:

```text
NAUTILUS_API_KEY_<slot number> -> Nautilus gateway credential pool
```

Also fill `SMTP_HOST`, `SMTP_PORT`, `SMTP_SECURITY`, `SMTP_USERNAME`,
`SMTP_PASSWORD`, `EMAIL_FROM`, and comma-separated `EMAIL_TO`.
`SMTP_SECURITY` accepts `starttls`, `ssl`, or `plain`. `EMAIL_SUBJECT_PREFIX`
is optional.

Validate and apply only after checking that the file contains real values:

```bash
kubectl apply --dry-run=client \
  -f deploy/ingestion/nautilus/secret.yaml
kubectl apply -f deploy/ingestion/nautilus/secret.yaml
kubectl -n ecepxie get secret \
  tree-ingestion-github tree-ingestion-huggingface tree-ingestion-secrets
```

Do not print Secret contents into logs and never commit `secret.yaml`.

## Step-by-step launch

### 1. Verify and push the source revision

The Pod can see only committed remote content:

```bash
git status --short
git rev-parse HEAD
git rev-parse origin/main
git log -1 --oneline origin/main
```

Commit and push configuration changes before launching when
`SOURCE_REVISION=main`.

### 2. Validate code and configuration locally

Static validation intentionally does not require prepared benchmark files or
mounted API-key Secrets. It prints the selected matrix, estimated provider
concurrency, optional cap, and per-model benchmark policy:

```bash
python -m deploy.ingestion.run_matrix \
  --config deploy/ingestion/run-config-longmemeval.yaml \
  --validate-only

python -m py_compile \
  deploy/ingestion/progress_state.py \
  deploy/ingestion/prepare_benchmarks.py \
  deploy/ingestion/run_matrix.py \
  deploy/ingestion/run_ingestion.py \
  deploy/ingestion/send_email.py

bash -n \
  deploy/ingestion/nautilus/entrypoint.sh \
  deploy/ingestion/launch.sh \
  deploy/ingestion/repository-sync.sh

pytest -q tests/deploy
```

An actual supervisor launch additionally verifies every numbered API key and
every dataset file before creating operational run state.

### 3. Confirm output safety

Before a new run, confirm:

- `DATA_REPO_BRANCH=main`, not `v1-partial-locomo`;
- `MIGRATE_LEGACY_UPLOAD_ROOTS=false`;
- each resolved model directory is absent, empty, or contains compatible v2
  manifests;
- no other Job writes the same `DATA_REPO_ROOT`; and
- context/output limits and endpoint model aliases are still supported.

Resume identity includes model/provider, prompt hashes, pipeline/rendering
configuration, capability limits, selected cases, and output root. Change the
output path for an intentionally incompatible run.

### 4. Dry-run Kubernetes validation

```bash
kubectl apply --dry-run=client \
  -f deploy/ingestion/nautilus/secret.yaml \
  -f deploy/ingestion/nautilus/deployment.yaml

kubectl apply --dry-run=server \
  -f deploy/ingestion/nautilus/secret.yaml \
  -f deploy/ingestion/nautilus/deployment.yaml

kubectl -n ecepxie get job,pod \
  -l app.kubernetes.io/name=tree-ingestion-runner
```

Do not launch a second writer merely because the Git checkpoint lock exists;
that lock serializes Git operations, not writes to ingestion case directories.

### 5. Launch the Job

Job Pod templates are immutable. Deleting the old Job object does not delete
the PVC or Hugging Face data:

```bash
kubectl -n ecepxie delete job tree-ingestion-v6 \
  --ignore-not-found

kubectl apply \
  -f deploy/ingestion/nautilus/secret.yaml \
  -f deploy/ingestion/nautilus/deployment.yaml

kubectl -n ecepxie get job tree-ingestion-v6
kubectl -n ecepxie get pods \
  -l job-name=tree-ingestion-v6 -o wide
```

Wait for the Pod and follow supervisor output:

```bash
kubectl -n ecepxie wait --for=condition=Ready pod \
  -l job-name=tree-ingestion-v6 --timeout=15m
kubectl -n ecepxie logs -f job/tree-ingestion-v6
```

Bootstrap installs the source package and PyYAML, checks Hugging Face auth,
fetches every selected benchmark at its catalog-pinned commit, verifies each
selected dataset, prepares the persistent dataset checkout, performs a startup
checkpoint, validates the run config, and finally replaces itself with the
Python supervisor.

## Monitor current progress

Get the Pod name:

```bash
POD_NAME=$(kubectl -n ecepxie get pod \
  -l job-name=tree-ingestion-v6 \
  -o jsonpath='{.items[0].metadata.name}')
```

Operational state is stored per Kubernetes launch:

```text
/state/ingestion-runs-v6/<run-id>/resolved-config.json
/state/ingestion-runs-v6/<run-id>/supervisor-status.json
/state/ingestion-runs-v6/<run-id>/status/locomo--gpt-oss.json
/state/ingestion-runs-v6/<run-id>/status/locomo--gemma.json
/state/ingestion-runs-v6/<run-id>/status/locomo--qwen3-small.json
/state/ingestion-runs-v6/<run-id>/logs/<task-id>.log
```

List current run state and read status JSON:

```bash
kubectl -n ecepxie exec "$POD_NAME" -- \
  find /state/ingestion-runs-v6 -maxdepth 3 -type f -print

kubectl -n ecepxie exec "$POD_NAME" -- sh -c \
  'for f in /state/ingestion-runs-v6/*/status/*.json; do echo "$f"; cat "$f"; done'
```

Each status contains `total`, `selected`, `started`, `succeeded`, `failed`,
`in_progress`, `active_workers`, `deferred`, `finished`, failed case IDs,
timestamps, final exit information, and the shared request limiter's live
request count and token reservation. Each active-worker entry includes its
worker ID and the current case position, case ID, session, turn, pass or retry
state, API/validation attempt, and elapsed time reported by ingestion. It
represents only its own run ID. Old logs and old manifests cannot inflate
current email counts.

`supervisor-status.json` and each progress email identify the earliest active
or pending benchmark, its selection position, allocated case-worker count, busy
case-worker count, live provider-request count, configured cap, and per-benchmark
task summary. A model's later benchmark task remains pending until that model's
previous task completes; another model may already be active on a later
benchmark. Final email includes one concise succeeded/failed task summary per
benchmark. Progress emails also include active-case rows and per-model limiter
limits, active request counts, and context-token reservations.

`selected` is the number of cases chosen for the task. `started` counts distinct
case IDs observed through the ingestion lifecycle callback, so retries do not
increment it. `in_progress` is current worker activity, while terminal failure
counts change only when a case settles. The final `CaseRunSummary` reconciles
the authoritative succeeded and failed totals. A case reused as already
complete during resume is selected and successful but is not counted as started
in the new launch because it never re-enters case processing.

Human worker logs remain separate:

```bash
kubectl -n ecepxie exec "$POD_NAME" -- sh -c \
  'tail -n 100 /state/ingestion-runs-v6/*/logs/*.log'
```

Inspect persistent output read-only:

```bash
kubectl -n ecepxie exec "$POD_NAME" -- \
  git -C /state/four_pass_ingestion-v6 status --short

kubectl -n ecepxie exec "$POD_NAME" -- \
  find /state/four_pass_ingestion-v6/locomo/locomo10/tag_graph/openai \
  -name ingestion_manifest.json -type f -print
```

Every 15 minutes the supervisor takes one serialized dataset checkpoint and
emails one matrix dashboard assembled from status JSON. Workers do not
commit, push, or send mail independently. At completion the supervisor performs
one final checkpoint and sends one aggregate final email. Checkpoints run in an
isolated process group, are terminated immediately if the Job receives a stop
signal, and time out after three minutes so a stalled Git lock or push cannot
hold the Job indefinitely. A post-`SIGKILL` reap is also bounded, so even an
uninterruptible child cannot hold the supervisor indefinitely.

For `split_archives_v1`, each case has a crash-safe dirty marker outside the
Git worktree. Periodic checkpoints stage and rebuild only marked case
directories; an active case remains marked across checkpoints. The
initialization marker and dirty journal live beside `DATA_REPO_ROOT`, so
ordinary Pod restarts do not repeat the migration scan. When auxiliary
publication is deferred, final checkpoints use the same journal instead of
rescanning the full corpus. Checkpoint commits are constructed directly from
the staged index; porcelain `git commit` is deliberately avoided because its
worktree refresh would rescan millions of ignored live-artifact files.

TagGraph auxiliary retention is tiered. A case-local `.resume/state.tar.gz`
contains decision audits and, while the case is unfinished, compatible prompt
caches. After successful completion, caches and the final `ingestion.log` move
into one deterministic `.archive/completed-cache-and-log.tar.gz`; the resume
bundle then contains only decision audits and the completion record. Recovery
diagnostics, raw invalid responses, and repeated provider-error debris are not
published. Fresh restores unpack resume bundles but deliberately leave cold
archives packed.

Resume is case-sequential. Active state is reusable only when stored notes and
their canonical decision audits form a contiguous prefix beginning at
interaction 1. Any gap, missing or orphan audit, duplicate/unexpected note
prefix, or audit identity error prevents selective interaction reuse. With
retry-until-complete enabled, the entire affected case directory is moved
atomically to model-level `_diagnostics/full_case_resets/` and that case starts
again at interaction 1. Later notes and ontology state are never retained
while an earlier interaction is regenerated. Work-plan construction enforces
the same contiguous-prefix rule independently of preflight.

The paper deployment sets `DATA_REPO_PUBLISH_ARTIFACTS=false` so the 15-minute
checkpoint path is limited to notes, ontologies, manifests, and compact bundle
metadata. Cold and resume bundles remain on the PVC and can be published in a
separate maintenance pass after ingestion; they never delay progress emails or
the final paper-output checkpoint. Primary-only periodic/final checkpoints do
not repack unfinished resume state; successful workers compact their own cases,
and a later maintenance pass can bundle untouched legacy state. The one-time
`repository-sync.sh compact`
command rebuilds the source index under these retention rules without deleting
the ignored working files needed by the live PVC continuation. Set
`DATA_REPO_BUNDLE_EXISTING_STATE_ON_COMPACT=false` when a large legacy tree
must resume immediately: the migration installs the ignore policy without
walking and repacking every historical cache first. Raw state stays on the PVC,
revisited cases compact themselves on completion, and untouched cold archival
can run later. With deferred artifact publication, the fresh source commit is
rebuilt from the durable primary branch's Git tree, so migration also avoids a
full `git add` walk over the legacy working tree. The paper migration uses
`DATA_REPO_REINITIALIZE_AFTER_COMPACTION=true`: after the new primary snapshot
is durably published, the PVC continues from a fresh single-root checkpoint
repository. It also sets `DATA_REPO_DELETE_BACKUP_AFTER_COMPACTION=false` so
deleting the superseded multi-million-object Git backup can run as later
maintenance rather than delaying ingestion startup.

## Success, retry, and resume

Wait for completion:

```bash
kubectl -n ecepxie wait --for=condition=complete \
  job/tree-ingestion-v6 --timeout=24h
kubectl -n ecepxie get job tree-ingestion-v6 -o wide
kubectl -n ecepxie logs job/tree-ingestion-v6
```

The Job succeeds only when:

- every matrix task exits successfully;
- no case settles as terminally failed;
- the final Hugging Face checkpoint succeeds; and
- every required progress/final email succeeds.

`backoffLimit: 0` prevents Kubernetes from starting a replacement Pod that
could obscure the original error. Successful model output remains resumable
even when another task fails.

To resume compatible v2 state, keep the same semantic configuration and output
paths, then recreate the Job using the launch commands. Preflight validates all
selected manifests and committed audit sidecars before workers mutate output.
Completed cases replay without provider calls or double-counting; compatible
prompt caches may be reused for incomplete cases.

An exactly zero-byte manifest is treated as interrupted artifact persistence,
not as a model failure. Preflight reconstructs it from the selected case and
current run identity only when the case has no notes or its existing notes have
durable audit/resume evidence; normal sidecar validation then still applies.
Malformed nonempty manifests, incompatible identities, and notes without
durable validation evidence remain hard resume failures. This isolates stale
empty artifacts without weakening provenance checks for actual content.

## Stop safely

```bash
kubectl -n ecepxie delete job tree-ingestion-v6
```

The supervisor sends `SIGTERM` to each worker process group and any active
checkpoint process group. After four minutes it sends `SIGKILL` to worker
process groups still running. It does not start a final checkpoint during
termination; the PVC and last pushed checkpoint remain. Node loss or a
Kubernetes-level `SIGKILL` cannot guarantee handlers.
Never delete `ysc-storage-claim` as routine Job cleanup.

## Add benchmarks or models

Edit the YAML selected by `RUN_CONFIG_PATH` unless Kubernetes infrastructure
also changes.

- Adding three benchmarks to the three checked-in models yields nine tasks.
- Add reusable definitions under `benchmark_catalog`, `provider_catalog`, and
  `model_catalog`.
- Give every benchmark a unique checkout path and output subtree.
- Keep the provider's complete API-key inventory in `provider_catalog`, then
  give each model an explicit allowed slot subset and `workers_per_key`.
- Select the desired names together in the consolidated `selection` block.
- Raise per-model concurrency only after verifying endpoint fair-use limits,
  aggregate context use, and Pod resources. Models sharing a provider may run
  concurrently when their model-specific limits permit it.
- Each model runs benchmarks sequentially in selection order; models may run
  different benchmarks concurrently.
- Set `max_total_provider_workers` to a positive integer to add a weighted cap,
  or leave it `null` to rely on the other finite concurrency controls.
- Do not add benchmark-specific checkout code to `entrypoint.sh`.

Run static validation and deployment tests after every change.

## Troubleshooting

### Config validation fails

The parser rejects unknown/missing fields, unsafe paths, duplicate outputs,
duplicate selections or checkout paths, unknown selected names,
overlapping/non-ascending slots, invalid types, nonpositive limits, and a model
selected for the run whose worker allocation exceeds an enabled global cap.
Inactive catalog models are not constrained by the current run's cap and may
reuse key slots. Benchmark preparation rejects
non-pinned selected revisions, origin mismatches, failed fetches, and missing
datasets. A real supervisor launch also rejects missing numbered provider keys.

### Pod is Pending or absent

```bash
kubectl -n ecepxie describe job tree-ingestion-v6
kubectl -n ecepxie get events --sort-by=.metadata.creationTimestamp
kubectl -n ecepxie get pvc ysc-storage-claim
```

Check admission policy, quota, scheduling, Secret names, and PVC events.

### Source or benchmark clone fails

Check source/LoCoMo repository URLs and revisions. The source credential helper
is temporary and does not embed the GitHub token in the remote URL.

### Hugging Face checkpoint fails

Check token write access, dataset URL/branch, and network reachability. The
checkout refuses an unexpected origin, divergent history, or a remote advance
while local output is uncommitted. A rejected push leaves local commits on the
PVC and makes the required final checkpoint fail.

### Resume rejects a manifest

Common causes are historical v1 output, changed model/provider/capability
identity, changed prompts or pipeline code, corrupt/missing audit sidecars, or
duplicate notes. Do not merge archival v1 output into dataset `main`; choose a
new output subtree for an intentionally incompatible run.

### Email fails

Validate SMTP host, port, security mode, sender, recipients, username, and
password. With `email_required: true`, ingestion continues after a progress
email error but the final Job result is failure, so monitoring failures cannot
be silently accepted.

## Final checklist

- [ ] Correct context, namespace, permissions, PVC, and resource quota.
- [ ] No other Job writes the destination checkout.
- [ ] Source/config changes are committed and pushed.
- [ ] Selected benchmark repositories, pinned commits, checkout paths, and dataset paths are correct.
- [ ] GitHub and Hugging Face Secrets exist and work.
- [ ] Every numbered API key selected by the run configuration matches the
      configured provider pool and can use its assigned model.
- [ ] Sequential benchmark order, continuation policy, estimated peak, and any
      optional provider-worker cap are intentional.
- [ ] SMTP settings and recipients are correct.
- [ ] Model aliases and context/output limits are currently supported.
- [ ] Dataset `main` is selected; archival v1 remains untouched.
- [ ] Legacy-root migration is disabled.
- [ ] Output roots are empty or v2-compatible.
- [ ] Static config, Python, shell, tests, and Kubernetes dry runs pass.
- [ ] Previous Job object is removed without deleting the PVC.
- [ ] Status, log, checkpoint, and email destinations are understood.
