# Run LoCoMo ingestion on NRP Nautilus

This directory contains a one-shot Kubernetes Job that runs LoCoMo four-pass
ingestion against an OpenAI-compatible API. The pod is CPU-only: it submits
requests to an existing endpoint and does not host a model or request a GPU.

The Job:

1. clones this source repository at a selected revision;
2. fetches LoCoMo at a pinned revision;
3. clones a Hugging Face dataset repository onto a persistent volume;
4. starts one ingestion process for each configured model;
5. writes notes, ontologies, manifests, caches, and audits into that checkout;
6. commits and pushes periodic and final checkpoints to Hugging Face; and
7. sends progress and final success or failure email.

The examples use namespace ecepxie, Job tree-ingestion-locomo-multi, and PVC
ysc-storage-claim. Replace them if your Nautilus allocation differs.

## V2 branch isolation policy

Four-pass ingestion requires explicit model capability values. The deployment
uses shared conservative values verified against all three configured models:
MODEL_CONTEXT_LIMIT=65536 and MODEL_OUTPUT_LIMIT=32768. runner-script.sh
validates and forwards them to the CLI as:

    --model-context-limit "$MODEL_CONTEXT_LIMIT"
    --model-output-limit "$MODEL_OUTPUT_LIMIT"

The NRP model catalog currently reports larger context windows for all three,
and live minimal requests confirmed that each accepts the 32,768 output-token
ceiling. Recheck the operator documentation before later runs because aliases
and capabilities can change.

The multi-model runner writes v2 results beneath the configurable
OUTPUT_RELATIVE_BASE. The checked-in base is:

    locomo/locomo10/tag_graph/openai/<model>

Hugging Face dataset main is reserved for v2 and later compatible output. The
partial historical LoCoMo v1 tree is preserved unchanged on branch
v1-partial-locomo at commit 49d0b9cdaec0e8cabd02493353b4d2cfea93a1dc.
Do not configure an ingestion Job to write to that archival branch.

OUTPUT_RELATIVE_BASE must be a safe relative path: it cannot be empty,
absolute, or contain a dot/dot-dot path segment. Each model name is appended by
the supervisor. A later run may resume only when its resulting model directory
contains a compatible v2 manifest.

## 1. Files in this deployment

| File | Purpose | Normally edited? |
| --- | --- | --- |
| README.md | Operator runbook | No |
| deployment.yaml | Job, repositories, models, retry policy, resources, and PVC | Yes, before a run |
| secret.example.yaml | Provider and SMTP Secret template without usable credentials | Copy it |
| secret.yaml | Local real provider/SMTP Secret; ignored by Git | Yes; never commit |
| multi-model-runner.sh | Shared setup, configurable per-model output paths, child processes, and progress email | Normally no |
| runner-script.sh | Ingestion CLI, checkpoints, and final email | Only for CLI plumbing |
| repository-sync.sh | Serialized Hugging Face clone, commit, and push lifecycle | No |
| run_ingestion_checked.py | Makes terminal case failures fail the Job | No |
| send_email.py | SMTP progress/completion/error client | No |

Run all commands from the repository root unless stated otherwise.

## 2. Requirements

### Local operator

- kubectl installed with the intended Nautilus context.
- Access to the target namespace.
- Permission to create/get/delete Jobs and Secrets and read Pods, logs, and
  events.
- A clean source commit pushed to SOURCE_REVISION.

Verify the context and permissions:

    kubectl config current-context
    kubectl config get-contexts
    kubectl auth can-i create jobs.batch -n ecepxie
    kubectl auth can-i delete jobs.batch -n ecepxie
    kubectl auth can-i create secrets -n ecepxie
    kubectl auth can-i get pods -n ecepxie
    kubectl auth can-i get pods/log -n ecepxie

### Cluster

- The namespace exists.
- The configured PVC exists and is Bound.
- The pod can reach GitHub, LoCoMo, the model endpoint, Hugging Face,
  PyPI/Debian mirrors, and the SMTP server.
- The pod can pull python:3.11 and install Git, Git LFS, certificates, and
  util-linux.
- The namespace has the requested CPU and memory available.

Verify the namespace and PVC:

    kubectl get namespace ecepxie
    kubectl -n ecepxie get pvc ysc-storage-claim

The checked-in Job requests 3 CPUs and 6 GiB and limits the container to 3.6
CPUs and 7,200 MiB.

### Credentials and external resources

You need:

- a GitHub token that can clone SOURCE_REPOSITORY at SOURCE_REVISION;
- a Hugging Face token with write access to HF_DATASET_REPO;
- an existing writable Hugging Face dataset repository;
- one or more API keys accepted by the selected endpoint; and
- SMTP credentials when EMAIL_REQUIRED=true.

The Job expects three Kubernetes Secrets:

| Secret | Required keys | Purpose |
| --- | --- | --- |
| tree-ingestion-github | GITHUB_TOKEN | Clone the private source repository |
| tree-ingestion-huggingface | HF_TOKEN | Clone and push the output dataset |
| tree-ingestion-secrets | Provider keys and SMTP settings | Model requests and notifications |

## 3. Values to fill in

### Source and benchmark fields in deployment.yaml

| Field | Checked-in value | What to enter |
| --- | --- | --- |
| metadata.namespace | ecepxie | Your namespace |
| metadata.name and JOB_NAME | tree-ingestion-locomo-multi | One consistent unique Job name |
| SOURCE_REPOSITORY | GitHub mem_retrieval URL | Repository containing the ingestion code |
| SOURCE_REVISION | main | Pushed branch, tag, or commit to clone |
| LOCOMO_REPOSITORY | snap-research/locomo | Normally unchanged |
| LOCOMO_REVISION | 3eb6f2c... | Pinned LoCoMo revision; change only deliberately |
| BENCHMARK | locomo | Leave unchanged for this bundle |
| DATASET_PATH | benchmark/locomo/data/locomo10.json | Dataset inside the cloned workspace |
| LIMIT | 10 | Maximum selected cases |

The source repository intentionally does not supply benchmark/locomo. Bootstrap
creates a nested checkout and fetches the pinned LoCoMo revision.

### Model and endpoint fields

| Field | Checked-in value | What to enter |
| --- | --- | --- |
| PROVIDER | openai | Provider adapter |
| MODELS | gpt-oss gemma qwen3-small | Space-separated endpoint model aliases |
| MODEL | multi | Supervisor label; child processes replace it |
| API_URL | empty | Empty uses https://ellm.nrp-nautilus.io/v1; otherwise full compatible base URL |
| MODEL_CONTEXT_LIMIT | 65536 | Shared context ceiling verified below all selected model limits |
| MODEL_OUTPUT_LIMIT | 32768 | Shared output ceiling accepted by all three live model aliases |
| WORKERS | 1 | Concurrent workers per API key, per model |
| API_KEYS_PER_MODEL | 2 | Non-overlapping numbered key slots assigned to each model |
| MAX_TOTAL_PROVIDER_WORKERS | 8 | Hard launch guard across all model processes |
| INGESTION_MODE | four-pass | Keep for v2 ingestion |
| OUTPUT_RELATIVE_BASE | locomo/locomo10/tag_graph/openai | V2 path on dataset main; model name is appended |

Each child inherits the Secret but receives a non-overlapping inclusive key
range. With three models, API_KEYS_PER_MODEL=2, and WORKERS=1, the Job runs at
most six provider requests concurrently. This remains below the configured
eight-request ceiling. The supervisor refuses to launch when the calculated
total exceeds MAX_TOTAL_PROVIDER_WORKERS.

Use either OPENAI_API_KEY or numbered keys such as OPENAI_API_KEY_1 and
OPENAI_API_KEY_2. Numbered keys are resolved in numeric order.

### Persistent output and checkpoints

| Field | Checked-in value | What to enter |
| --- | --- | --- |
| HF_DATASET_REPO | TGMR/four_pass_ingestion | Writable dataset identifier |
| DATA_REPO_URL | matching Hugging Face URL | URL for the same dataset |
| DATA_REPO_BRANCH | main | Branch receiving checkpoints |
| DATA_REPO_ROOT | /state/four_pass_ingestion | Persistent Git checkout |
| claimName | ysc-storage-claim | Existing Bound PVC |
| HF_SYNC_INTERVAL_SECONDS | 900 | Positive checkpoint interval |
| MIGRATE_LEGACY_UPLOAD_ROOTS | false | Prevent old PVC upload roots from repopulating clean v2 main |

The dataset's v1-partial-locomo branch is the recovery copy for historical v1
data. Before the first v2 launch, confirm each resulting model directory is
absent or empty on main. For a resume, it must contain a compatible v2
manifest. Keep legacy upload-root migration disabled so old PVC recovery trees
cannot be copied back into main.

### Retry, timeout, and notification fields

| Field | Default | Meaning |
| --- | ---: | --- |
| PROVIDER_ATTEMPTS | 3 | Transport/provider attempts per request |
| VALIDATION_ATTEMPTS | 3 | Regenerations after invalid structured output |
| CASE_ATTEMPTS | 3 | Immediate whole-case attempts |
| DEFERRED_MAX_ATTEMPTS | 3 | Persisted deferred retries per failed case |
| REQUEST_TIMEOUT | 120 | Per-request timeout in seconds |
| HF_SYNC_INTERVAL_SECONDS | 900 | Git checkpoint interval |
| PROGRESS_EMAIL_INTERVAL_SECONDS | 3600 | Progress email interval |
| EMAIL_REQUIRED | true | Final email failure fails the model runner |
| terminationGracePeriodSeconds | 300 | Shutdown handler window |
| backoffLimit | 0 | No Kubernetes replacement pod after failure |

Deferred retry counters persist under each model output root across Job
recreation.

## 4. Prepare and verify the source revision

The pod shallow-clones SOURCE_REVISION. Uncommitted local changes are invisible.

    git status --short
    git rev-parse HEAD
    git rev-parse origin/main
    git log -1 --oneline origin/main

When SOURCE_REVISION=main, commit and push the selected deployment values before
launch so the pod clones the intended configuration.

## 5. Create the Kubernetes Secrets

### GitHub source token

Read tokens interactively so their values do not enter shell history:

    read -rsp 'GitHub token: ' GITHUB_TOKEN_VALUE; echo
    kubectl -n ecepxie create secret generic tree-ingestion-github \
      --from-literal=GITHUB_TOKEN="$GITHUB_TOKEN_VALUE" \
      --dry-run=client -o yaml | kubectl apply -f -
    unset GITHUB_TOKEN_VALUE

### Hugging Face write token

    read -rsp 'Hugging Face token: ' HF_TOKEN_VALUE; echo
    kubectl -n ecepxie create secret generic tree-ingestion-huggingface \
      --from-literal=HF_TOKEN="$HF_TOKEN_VALUE" \
      --dry-run=client -o yaml | kubectl apply -f -
    unset HF_TOKEN_VALUE

### Provider and SMTP Secret

Create the ignored local file:

    cp deploy/nautilus/ingestion/secret.example.yaml \
      deploy/nautilus/ingestion/secret.yaml

Fill in:

- OPENAI_API_KEY or numbered OPENAI_API_KEY_N values;
- SMTP_HOST, SMTP_PORT, and SMTP_SECURITY;
- SMTP_USERNAME and SMTP_PASSWORD when authentication is required;
- EMAIL_FROM;
- comma-separated EMAIL_TO; and
- optional EMAIL_SUBJECT_PREFIX.

SMTP_SECURITY accepts starttls, ssl, or plain. Gmail generally requires an app
password when two-factor authentication is enabled. STARTTLS normally uses port
587 and implicit SSL normally uses port 465.

Verify that the real file is ignored, validate it, and apply it:

    git check-ignore -v deploy/nautilus/ingestion/secret.yaml
    kubectl apply --dry-run=client \
      -f deploy/nautilus/ingestion/secret.yaml
    kubectl apply -f deploy/nautilus/ingestion/secret.yaml

Confirm only Secret names, never print their values:

    kubectl -n ecepxie get secret \
      tree-ingestion-github \
      tree-ingestion-huggingface \
      tree-ingestion-secrets

If email is intentionally optional, set EMAIL_REQUIRED=false. The
tree-ingestion-secrets object must still exist because the pod imports it
through envFrom.

## 6. Preflight the run

Confirm manually:

- SOURCE_REVISION exists remotely and the GitHub token can read it.
- HF_DATASET_REPO, DATA_REPO_URL, and DATA_REPO_BRANCH refer to one writable
  dataset.
- DATA_REPO_BRANCH is main, not the archival v1-partial-locomo branch.
- OUTPUT_RELATIVE_BASE is the intended safe relative path.
- MIGRATE_LEGACY_UPLOAD_ROOTS is false for the clean v2 run.
- Resulting model roots are empty or contain compatible v2 manifests.
- Every model alias exists at API_URL.
- MODEL_CONTEXT_LIMIT and MODEL_OUTPUT_LIMIT are verified and forwarded.
- API key ranges exist and total provider workers fit endpoint quota.
- The PVC is Bound.
- No other Job writes to the same DATA_REPO_ROOT.

Validate locally and through the Kubernetes API:

    kubectl apply --dry-run=client \
      -f deploy/nautilus/ingestion/secret.yaml \
      -f deploy/nautilus/ingestion/deployment.yaml

    kubectl apply --dry-run=server \
      -f deploy/nautilus/ingestion/secret.yaml \
      -f deploy/nautilus/ingestion/deployment.yaml

Check for another writer:

    kubectl -n ecepxie get job,pod \
      -l app.kubernetes.io/name=tree-ingestion-runner

The Git lock serializes checkpoints but does not make two independent Jobs safe
to write the same case directories.

## 7. Launch

Job pod templates are immutable. Delete only the previous Job object before
applying a revised run. This does not delete the PVC or Hugging Face data.

    kubectl -n ecepxie delete job tree-ingestion-locomo-multi \
      --ignore-not-found

    kubectl apply \
      -f deploy/nautilus/ingestion/secret.yaml \
      -f deploy/nautilus/ingestion/deployment.yaml

Confirm exactly one Job and one Pod:

    kubectl -n ecepxie get job tree-ingestion-locomo-multi
    kubectl -n ecepxie get pods \
      -l job-name=tree-ingestion-locomo-multi -o wide

Wait for readiness and follow logs:

    kubectl -n ecepxie wait \
      --for=condition=Ready pod \
      -l job-name=tree-ingestion-locomo-multi \
      --timeout=15m

    kubectl -n ecepxie logs -f \
      job/tree-ingestion-locomo-multi

Startup installs OS/Python dependencies, clones two repositories, authenticates
Hugging Face, and performs a startup checkpoint before the first model request.

## 8. Monitor

    kubectl -n ecepxie get job,pod \
      -l app.kubernetes.io/name=tree-ingestion-runner

    kubectl -n ecepxie describe job tree-ingestion-locomo-multi

    kubectl -n ecepxie get events \
      --sort-by=.metadata.creationTimestamp

Get the pod name for inspection:

    POD_NAME=$(kubectl -n ecepxie get pod \
      -l job-name=tree-ingestion-locomo-multi \
      -o jsonpath='{.items[0].metadata.name}')
    kubectl -n ecepxie logs "$POD_NAME"

Persistent model logs are written under:

    /state/ingestion-logs/gpt-oss.log
    /state/ingestion-logs/gemma.log
    /state/ingestion-logs/qwen3-small.log

Inspect the persistent checkout without modifying it:

    kubectl -n ecepxie exec "$POD_NAME" -- \
      git -C /state/four_pass_ingestion status --short

    kubectl -n ecepxie exec "$POD_NAME" -- \
      find /state/four_pass_ingestion/locomo/locomo10/tag_graph/openai \
      -name ingestion_manifest.json -type f -print

Progress email reports model process state, case progress, manifests, notes,
failed-response artifacts, and terminal/fatal records. Progress-email failure
does not stop ingestion. Final email obeys EMAIL_REQUIRED.

Periodic and final checkpoint commits are serialized with a PVC-backed flock.
They never force-push. A rejected push leaves the local commit on the PVC and
makes a required final checkpoint fail visibly.

## 9. Determine success

    kubectl -n ecepxie wait \
      --for=condition=complete \
      job/tree-ingestion-locomo-multi \
      --timeout=24h

    kubectl -n ecepxie get job tree-ingestion-locomo-multi -o wide
    kubectl -n ecepxie logs job/tree-ingestion-locomo-multi

A successful Job means:

- every model process ended naturally;
- no case settled as terminally failed;
- the final Hugging Face checkpoint succeeded; and
- required final email succeeded.

Setup, ingestion, terminal-case detection, final upload, or required email
failure makes the Job fail. backoffLimit=0 prevents an automatic replacement
pod from obscuring the original error.

## 10. Resume a compatible v2 run

Resume is automatic when the Job is recreated with identical semantic identity
and output roots. Keep unchanged:

- benchmark and selected cases;
- provider and model;
- ingestion and rendering modes;
- pipeline version and prompt hashes;
- model context/output limits;
- all configuration-fingerprint inputs; and
- output directory.

    kubectl -n ecepxie delete job tree-ingestion-locomo-multi \
      --ignore-not-found
    kubectl apply \
      -f deploy/nautilus/ingestion/secret.yaml \
      -f deploy/nautilus/ingestion/deployment.yaml

Preflight validates every selected manifest and committed audit sidecar before
workers start. Missing, corrupt, v1, or identity-mismatched committed state
fails before new output mutation. Uncommitted cases may reuse compatible prompt
caches. Committed cases reuse notes and sidecars without provider calls or
double-counting.

Changing model limits, provider identity, prompt hashes, or another fingerprint
input is a new run, not a resume. Use a new clean output root.

## 11. Stop gracefully

    kubectl -n ecepxie delete job tree-ingestion-locomo-multi

The five-minute termination grace period allows child runners to stop, wait for
an active checkpoint, attempt a final push, and send final email. Node loss or
SIGKILL cannot guarantee those handlers, but the PVC and last pushed checkpoint
remain available.

Never delete ysc-storage-claim during normal Job cleanup.

## 12. Troubleshooting

### No Pod is created

    kubectl -n ecepxie describe job tree-ingestion-locomo-multi
    kubectl -n ecepxie get events --sort-by=.metadata.creationTimestamp

Check quota, admission policy, Secret names, and the PVC.

### Pod remains Pending

    kubectl -n ecepxie describe pod "$POD_NAME"
    kubectl -n ecepxie get pvc ysc-storage-claim

Inspect scheduling and volume events.

### Source clone fails

Check SOURCE_REPOSITORY, SOURCE_REVISION, and
tree-ingestion-github/GITHUB_TOKEN. The temporary credential helper does not
embed the token in the Git remote URL.

### Hugging Face authentication or push fails

Check that HF_TOKEN can write the selected dataset. The checkout refuses to
continue when its origin differs from DATA_REPO_URL, histories diverge, or
origin advances while uncommitted output exists.

### Four-pass ingestion says model limits are required or invalid

MODEL_CONTEXT_LIMIT or MODEL_OUTPUT_LIMIT is empty or not a positive integer.
Fill both deployment fields with endpoint-supported values. runner-script.sh
rejects missing, zero, negative, or non-integer values before ingestion starts.

### Resume rejects a manifest

Common causes:

- historical four_pass_hierarchical_v1 output;
- different provider, model, or capability fingerprint;
- changed prompts or pipeline code;
- missing or malformed committed audit sidecars; or
- duplicate notes for one interaction.

Do not copy rejected historical output from v1-partial-locomo into main. Select
a new clean OUTPUT_RELATIVE_BASE when the existing v2 path is incompatible.

### One model succeeds and another fails

The supervisor waits for every model and fails if any child fails. Successful
output remains on the PVC and is included in checkpoints. Correct the failure
and resume using compatible configuration.

### Final email fails

Validate SMTP host, port, security mode, sender, recipients, username, and
password. With EMAIL_REQUIRED=true, final-email failure fails the Job even when
ingestion and the final push succeeded.

## 13. Final pre-launch checklist

- [ ] Correct Kubernetes context and namespace confirmed.
- [ ] Required permissions confirmed.
- [ ] PVC exists and is Bound.
- [ ] No other Job writes the same dataset checkout.
- [ ] Source revision is committed and pushed.
- [ ] GitHub source Secret exists.
- [ ] Hugging Face dataset exists and its token can write.
- [ ] Provider model aliases and API keys are valid.
- [ ] Model capabilities are verified and forwarded.
- [ ] Dataset main is selected; v1-partial-locomo remains archival/read-only.
- [ ] OUTPUT_RELATIVE_BASE is safe and intentional.
- [ ] MIGRATE_LEGACY_UPLOAD_ROOTS is false.
- [ ] Resulting model roots are empty or v2-compatible.
- [ ] Historical v1 output remains untouched on v1-partial-locomo.
- [ ] API key ranges and total worker concurrency fit endpoint quota.
- [ ] SMTP is valid or email is explicitly optional.
- [ ] Client and server dry runs pass.
- [ ] Previous Job object is deleted without deleting the PVC.
- [ ] Logs, recipients, and checkpoint destination are known.
