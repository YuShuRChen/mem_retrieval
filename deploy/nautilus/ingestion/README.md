# Run benchmark ingestion on NRP Nautilus

This directory deploys a CPU-only Kubernetes Job that sends four-pass ingestion
requests to an existing OpenAI-compatible endpoint. It currently runs all ten
LoCoMo cases for `gpt-oss`, `gemma`, and `qwen3-small`.

The runtime has four boundaries:

1. `deployment.yaml` supplies Kubernetes infrastructure and Secrets.
2. `entrypoint.sh` installs dependencies and prepares source, benchmark, and
   Hugging Face repositories.
3. `run_matrix.py` expands `run-config.yaml`, schedules workers, checkpoints
   output, and sends aggregate email.
4. Each `run_ingestion.py` process calls the Python ingestion API for exactly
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
| `run-config.yaml` | Benchmarks, models, limits, retries, concurrency, output, email/checkpoint intervals | Before a run |
| `entrypoint.sh` | Container bootstrap only | Rarely |
| `prepare_benchmarks.py` | Fetch selected benchmark Git sources at pinned commits | Rarely |
| `run_matrix.py` | Matrix supervisor and strict config validation | Rarely |
| `run_ingestion.py` | One benchmark/model ingestion worker | Rarely |
| `progress_state.py` | Atomic operational status schema | No |
| `repository-sync.sh` | Serialized Hugging Face Git lifecycle | No |
| `send_email.py` | SMTP progress/final notifications | No |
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
- Six usable endpoint API-key slots for the checked-in matrix.
- SMTP delivery when `run.email_required: true`.

```bash
kubectl get namespace ecepxie
kubectl -n ecepxie get pvc ysc-storage-claim
```

The checked-in Job requests 3 CPU and 6 GiB, with limits of 3.6 CPU and
7,200 MiB. It does not request a GPU because the models are hosted elsewhere.

## Configuration boundaries

### Infrastructure fields in `deployment.yaml`

Review these fields before deploying:

| Field | Checked-in value | Meaning |
| --- | --- | --- |
| `metadata.namespace` | `ecepxie` | Target namespace |
| `metadata.name`, `JOB_NAME` | `tree-ingestion-v6` | Job identity |
| `SOURCE_REPOSITORY` | project GitHub URL | Source cloned into the Pod |
| `SOURCE_REVISION` | `ingestion-v6` | Immutable v6 source tag |
| `HF_DATASET_REPO` | `TGMR/four_pass_ingestion` | Destination dataset identifier |
| `DATA_REPO_URL` | matching Hugging Face URL | Destination Git remote |
| `DATA_REPO_BRANCH` | `four-pass-v6` | Clean branch receiving v6 checkpoints |
| `DATA_REPO_ROOT` | `/state/four_pass_ingestion-v6` | Separate stable resumable v6 output checkout |
| `RUN_CONFIG_PATH` | checked-in YAML | Declarative experiment config |
| `DATA_REPO_LOCK_FILE` | `/state/.four-pass-ingestion-v6.lock` | Separate dataset-checkout lock |
| `INGESTION_RUNS_ROOT` | `/state/ingestion-runs-v6` | Separate per-launch operational state |
| `API_URL` | empty | Empty uses the repository default endpoint |
| `claimName` | `ysc-storage-claim` | Existing PVC |

Keep `MIGRATE_LEGACY_UPLOAD_ROOTS=false`. Historical output remains preserved
on its existing dataset branches; it must not be copied into the clean
`four-pass-v6` branch.

### Experiment fields in `run-config.yaml`

`run` controls orchestration:

| Field | Meaning |
| --- | --- |
| `output_relative_base` | Optional safe prefix inside `DATA_REPO_ROOT` |
| `max_parallel_runs` | Maximum model-task processes within the current benchmark |
| `max_total_provider_workers` | Optional weighted cap; `null` disables this additional cap |
| `benchmark_execution` | Must be `sequential`; benchmarks run in selection order |
| `continue_after_benchmark_failure` | Whether later benchmarks run after a failed benchmark phase |
| `checkpoint_interval_seconds` | Hugging Face commit/push interval |
| `progress_email_interval_seconds` | Aggregate progress-email interval |
| `email_required` | Any progress/final email failure makes the final Job fail |

`selection` is the only block changed to choose the current experiment:

```yaml
selection:
  benchmarks:
    - name: locomo
      limit: 10
  models:
    - gpt-oss
    - gemma
    - qwen3-small
```

Benchmark limits belong to the selection because they may vary per run. The
supervisor rejects duplicate selections and names absent from their catalogs.

Every `benchmark_catalog` entry defines:

- a catalog key used as its benchmark name;
- `source.type: git`;
- a repository URL;
- a revision field, replaced with a full pinned 40-character commit before selection;
- a safe, unique repository-relative checkout path;
- a safe dataset path relative to that checkout; and
- a safe output subtree.

All catalog entries are structurally validated, but only selected benchmarks
must contain deployable repository/revision values and are fetched.
`prepare_benchmarks.py` verifies an existing checkout's origin, fetches the
configured commit, checks out that exact revision, and confirms the selected
dataset exists. The task receives the combined checkout-plus-dataset path.

Every `model_catalog` entry defines:

- a catalog key used as its endpoint model name;
- the `provider` adapter;
- nonempty, ascending `api_key_slots`;
- a positive `context_limit`; and
- a positive `output_limit`.

`ingestion` controls the Python ingestion API:

| Field | Checked-in value | Meaning |
| --- | ---: | --- |
| `mode` | `four-pass` | Required ingestion mode |
| `workers_per_key` | 1 | Provider workers allocated per selected key |
| `provider_attempts` | 3 | Provider/transport attempts |
| `validation_attempts` | 3 | Structured-response regeneration attempts |
| `case_attempts` | 3 | Immediate whole-case attempts |
| `deferred_max_attempts` | 3 | Deferred retries before terminal failure |
| `request_timeout_seconds` | 120 | Timeout for one provider request |
| `retry_failed_cases_until_complete` | true | Enable deferred case retries |

The supervisor expands only the selected benchmark/model Cartesian product.
The checked-in selection resolves to:

```text
locomo × gpt-oss     -> locomo/locomo10/tag_graph/openai/gpt-oss
locomo × gemma       -> locomo/locomo10/tag_graph/openai/gemma
locomo × qwen3-small -> locomo/locomo10/tag_graph/openai/qwen3-small
```

Different models may run concurrently. Multiple benchmarks for the same model
do not overlap: all selected model tasks for one benchmark must exit before any
task for the next selected benchmark starts. Within that phase,
`max_parallel_runs` limits model-task processes. Each model's selected key slots
and `workers_per_key` determine that task's provider-worker weight.

The checked-in `max_total_provider_workers: null` disables the additional
weighted cap. Concurrency remains finite because only the selected models for
one benchmark can run, each model has a finite key list and worker count, and
`max_parallel_runs` still applies. To enable a cap later, replace `null` with a
positive integer. Validation reports the uncapped estimated peak by sorting the
selected model weights and summing the largest `max_parallel_runs` weights.
Benchmark count never multiplies this instantaneous estimate because benchmark
phases are sequential. A run succeeding above eight provider workers only
demonstrates accepted concurrency for that run; it does not establish that
higher concurrency improves throughput.

With `continue_after_benchmark_failure: true`, sibling model tasks finish and
later benchmark phases still run, but any task failure makes the final Job
nonzero. With `false`, already launched siblings still finish, later benchmark
tasks receive explicit `not_run` status, and the Job fails.

Paths must be relative and cannot contain `.` or `..`. Task output paths must
be unique. The YAML contains key slot numbers only, never credentials. Key-slot
overlap is rejected among models selected together; inactive catalog models may
reuse a pool because they launch no workers. The redacted resolved configuration
records selected benchmark definitions, including source revisions, and fully
resolved tasks, but not inactive catalog entries.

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
cp deploy/nautilus/ingestion/secret.example.yaml \
  deploy/nautilus/ingestion/secret.yaml
git check-ignore -v deploy/nautilus/ingestion/secret.yaml
```

Fill all six configured provider slots:

```text
OPENAI_API_KEY_1, OPENAI_API_KEY_2  -> gpt-oss
OPENAI_API_KEY_3, OPENAI_API_KEY_4  -> gemma
OPENAI_API_KEY_5, OPENAI_API_KEY_6  -> qwen3-small
```

Also fill `SMTP_HOST`, `SMTP_PORT`, `SMTP_SECURITY`, `SMTP_USERNAME`,
`SMTP_PASSWORD`, `EMAIL_FROM`, and comma-separated `EMAIL_TO`.
`SMTP_SECURITY` accepts `starttls`, `ssl`, or `plain`. `EMAIL_SUBJECT_PREFIX`
is optional.

Validate and apply only after checking that the file contains real values:

```bash
kubectl apply --dry-run=client \
  -f deploy/nautilus/ingestion/secret.yaml
kubectl apply -f deploy/nautilus/ingestion/secret.yaml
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
concurrency, optional cap, and sequential benchmark policy:

```bash
python deploy/nautilus/ingestion/run_matrix.py \
  --config deploy/nautilus/ingestion/run-config.yaml \
  --validate-only

python -m py_compile \
  deploy/nautilus/ingestion/progress_state.py \
  deploy/nautilus/ingestion/prepare_benchmarks.py \
  deploy/nautilus/ingestion/run_matrix.py \
  deploy/nautilus/ingestion/run_ingestion.py \
  deploy/nautilus/ingestion/send_email.py

bash -n \
  deploy/nautilus/ingestion/entrypoint.sh \
  deploy/nautilus/ingestion/repository-sync.sh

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
  -f deploy/nautilus/ingestion/secret.yaml \
  -f deploy/nautilus/ingestion/deployment.yaml

kubectl apply --dry-run=server \
  -f deploy/nautilus/ingestion/secret.yaml \
  -f deploy/nautilus/ingestion/deployment.yaml

kubectl -n ecepxie get job,pod \
  -l app.kubernetes.io/name=tree-ingestion-runner
```

Do not launch a second writer merely because the Git checkpoint lock exists;
that lock serializes Git operations, not writes to ingestion case directories.

### 5. Launch the Job

Job Pod templates are immutable. Deleting the old Job object does not delete
the PVC or Hugging Face data:

```bash
kubectl -n ecepxie delete job tree-ingestion-locomo-multi \
  --ignore-not-found

kubectl apply \
  -f deploy/nautilus/ingestion/secret.yaml \
  -f deploy/nautilus/ingestion/deployment.yaml

kubectl -n ecepxie get job tree-ingestion-locomo-multi
kubectl -n ecepxie get pods \
  -l job-name=tree-ingestion-locomo-multi -o wide
```

Wait for the Pod and follow supervisor output:

```bash
kubectl -n ecepxie wait --for=condition=Ready pod \
  -l job-name=tree-ingestion-locomo-multi --timeout=15m
kubectl -n ecepxie logs -f job/tree-ingestion-locomo-multi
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
  -l job-name=tree-ingestion-locomo-multi \
  -o jsonpath='{.items[0].metadata.name}')
```

Operational state is stored per Kubernetes launch:

```text
/state/ingestion-runs/<run-id>/resolved-config.json
/state/ingestion-runs/<run-id>/supervisor-status.json
/state/ingestion-runs/<run-id>/status/locomo--gpt-oss.json
/state/ingestion-runs/<run-id>/status/locomo--gemma.json
/state/ingestion-runs/<run-id>/status/locomo--qwen3-small.json
/state/ingestion-runs/<run-id>/logs/<task-id>.log
```

List current run state and read status JSON:

```bash
kubectl -n ecepxie exec "$POD_NAME" -- \
  find /state/ingestion-runs -maxdepth 3 -type f -print

kubectl -n ecepxie exec "$POD_NAME" -- sh -c \
  'for f in /state/ingestion-runs/*/status/*.json; do echo "$f"; cat "$f"; done'
```

Each status contains `total`, `selected`, `started`, `succeeded`, `failed`,
`in_progress`, `deferred`, `finished`, failed case IDs, timestamps, and final
exit information. It represents only its own run ID. Old logs and old manifests
cannot inflate current email counts.

`supervisor-status.json` and each progress email identify the current benchmark,
its selection position, phase status, active provider-worker weight, configured
cap, and per-benchmark task summary. Future benchmark tasks appear as pending
in the dashboard but have no worker process or task status file until their
phase begins. After a phase completes, the next dashboard identifies the next
benchmark. Final email includes one concise succeeded/failed task summary per
benchmark.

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
  'tail -n 100 /state/ingestion-runs/*/logs/*.log'
```

Inspect persistent output read-only:

```bash
kubectl -n ecepxie exec "$POD_NAME" -- \
  git -C /state/four_pass_ingestion status --short

kubectl -n ecepxie exec "$POD_NAME" -- \
  find /state/four_pass_ingestion/locomo/locomo10/tag_graph/openai \
  -name ingestion_manifest.json -type f -print
```

Every 15 minutes the supervisor takes one serialized dataset checkpoint and
emails one matrix dashboard assembled from status JSON. Workers do not
commit, push, or send mail independently. At completion the supervisor performs
one final checkpoint and sends one aggregate final email.

## Success, retry, and resume

Wait for completion:

```bash
kubectl -n ecepxie wait --for=condition=complete \
  job/tree-ingestion-locomo-multi --timeout=24h
kubectl -n ecepxie get job tree-ingestion-locomo-multi -o wide
kubectl -n ecepxie logs job/tree-ingestion-locomo-multi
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

## Stop safely

```bash
kubectl -n ecepxie delete job tree-ingestion-locomo-multi
```

The supervisor sends `SIGTERM` to each worker process group. After four minutes
it sends `SIGKILL` to any process group still running, reserving roughly one
minute of the Kubernetes grace period for the final checkpoint and email. Node
loss or a Kubernetes-level `SIGKILL` cannot guarantee handlers, but the PVC and
last pushed checkpoint remain.
Never delete `ysc-storage-claim` as routine Job cleanup.

## Add benchmarks or models

Edit only `run-config.yaml` unless Kubernetes infrastructure also changes.

- Adding three benchmarks to the three checked-in models yields nine tasks.
- Add reusable definitions under `benchmark_catalog` and `model_catalog`.
- Give every benchmark a unique checkout path and output subtree.
- Give models selected together non-overlapping key slots for their provider.
- Select the desired names together in the consolidated `selection` block.
- Raise concurrency only after verifying endpoint quota and Pod resources.
- Benchmarks run sequentially in selection order; models may overlap only within
  the current benchmark.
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
kubectl -n ecepxie describe job tree-ingestion-locomo-multi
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
- [ ] All six numbered API keys match the configured model slots.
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
