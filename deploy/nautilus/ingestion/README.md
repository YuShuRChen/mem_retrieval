# LoCoMo ingestion on NRP Nautilus

This bundle runs LoCoMo four-pass ingestion as a one-shot, CPU-only
Kubernetes `Job` in the `ecepxie` namespace. The pod orchestrates requests to
the OpenAI-compatible Nautilus API; it does not host a model or request a GPU.

The PVC contains a normal Git checkout at `/state/four_pass_ingestion`, which
corresponds to `data/four_pass_ingestion` in a local source checkout. Generated
files are written directly into that repository. While ingestion runs, the
runner creates and pushes a checkpoint commit to the
[`TGMR/four_pass_ingestion`](https://huggingface.co/datasets/TGMR/four_pass_ingestion)
dataset every 15 minutes. It performs one mandatory final Git push and then
sends an SMTP email reporting either natural completion or an error.
While any model is still running, the supervisor also sends an hourly progress
email with a dashboard row for every model process.

Both model processes share the checkout. A PVC-backed `flock` serializes
`git add`, commit, and push operations so the Git index is never accessed by
two checkpoints concurrently. Checkpoints never force-push; rejected pushes
remain committed on the PVC and make a required final checkpoint fail visibly.

## 1. Configuration

The checked-in defaults run:

```text
benchmark: locomo
dataset: benchmark/locomo/data/locomo10.json
provider/resume models: openai/{gemma,qwen3-small}
local outputs: data/four_pass_ingestion/locomo/locomo10/tag_graph/openai/<model>
Nautilus outputs: /state/four_pass_ingestion/locomo/locomo10/tag_graph/openai/<model>
limit: 10
workers: 1 per API key
deferred retries: at most 3 per case
```

GPT-OSS is intentionally absent from the resume deployment because its ten
LoCoMo cases are already complete in the dataset checkout.

The current local Secret contains 20 numbered OpenAI-compatible keys. Because
LoCoMo has 10 cases, this configuration can run all 10 cases concurrently;
additional keys remain idle rather than creating duplicate case work.

With an empty `API_URL`, the repository's OpenAI client uses
`https://ellm.nrp-nautilus.io/v1`. Set `API_URL` in `deployment.yaml` only when
using another OpenAI-compatible endpoint.

The pod imports every key in `tree-ingestion-secrets`. This supports either
`OPENAI_API_KEY` or numbered keys such as `OPENAI_API_KEY_1` and
`OPENAI_API_KEY_2`. Numbered keys are resolved in numeric order, and the total
concurrency is `WORKERS × number of keys`.

The private source clone uses the dedicated namespace Secret
`tree-ingestion-github` with key `GITHUB_TOKEN`. The bootstrap credential helper
reads it from the pod environment and does not embed the token in the Git
remote URL.

Hugging Face Git operations similarly use the dedicated Secret
`tree-ingestion-huggingface` with key `HF_TOKEN`. The checked token must have
write access to `TGMR/four_pass_ingestion`.

Create the Secret without committing its values:

```bash
kubectl -n ecepxie create secret generic tree-ingestion-secrets \
  --from-literal=OPENAI_API_KEY='model_api_key' \
  --from-literal=SMTP_HOST='smtp.gmail.com' \
  --from-literal=SMTP_PORT='587' \
  --from-literal=SMTP_SECURITY='starttls' \
  --from-literal=SMTP_USERNAME='sender@example.com' \
  --from-literal=SMTP_PASSWORD='smtp_app_password' \
  --from-literal=EMAIL_FROM='sender@example.com' \
  --from-literal=EMAIL_TO='recipient@example.com'
```

For multiple model keys, replace the singular key with repeated
`--from-literal=OPENAI_API_KEY_1=...`, `OPENAI_API_KEY_2=...`, and so on. Gmail
requires an app password when two-factor authentication is enabled. Other SMTP
providers can use `SMTP_SECURITY=ssl` (normally port 465) or `plain`.

The complete schema is documented in `secret.example.yaml`. Keep real values
in the ignored `secret.yaml`; never put a real Secret manifest or token in Git.

## 2. Validate and launch

The Job clones `SOURCE_REVISION=main`, so deployment changes must be committed
and pushed to the source repository before launching it. Because `benchmark/`
is intentionally Git-ignored in the main repository, bootstrap also fetches the
public LoCoMo dataset at pinned revision
`3eb6f2c585f5e1699204e3c3bdf7adc5c28cb376`.

Validate locally without changing the cluster:

```bash
kubectl apply --dry-run=client \
  -f deploy/nautilus/ingestion/secret.yaml \
  -f deploy/nautilus/ingestion/deployment.yaml
```

Kubernetes Job pod templates are immutable. Delete only the previous Job
objects before applying a revised run; the PVC and Hugging Face data are
unaffected:

```bash
kubectl -n ecepxie delete job \
  tree-ingestion-locomo-gemma \
  tree-ingestion-locomo-qwen3-small \
  tree-ingestion-locomo-gpt-oss \
  tree-ingestion-locomo-multi \
  --ignore-not-found
kubectl apply \
  -f deploy/nautilus/ingestion/secret.yaml \
  -f deploy/nautilus/ingestion/deployment.yaml
```

## 3. Monitor

The Job installs dependencies once and starts two ingestion processes in one
pod. Each process receives its own model identity, output directory, periodic
checkpoint loop, and completion/error email. A shared file lock serializes
Git checkpoints so concurrent processes cannot race the dataset index. The
hourly dashboard reports process state, completed and started cases, notes,
failed-response artifacts, and terminal/fatal failure records. Set
`PROGRESS_EMAIL_INTERVAL_SECONDS` to change the default 3600-second interval.

```bash
kubectl -n ecepxie get job,pod \
  -l app.kubernetes.io/name=tree-ingestion-runner

kubectl -n ecepxie logs -f \
  job/tree-ingestion-locomo-multi
```

A successful natural ending with zero terminal case failures leaves the Job in
`Complete`; a runner, ingestion, terminal-case, final-upload, or required-email
failure leaves it in `Failed`. The Job has
`backoffLimit: 0`, so Kubernetes will not create a fresh retry pod that could
hide the original error. Reapplying a new Job resumes from the PVC output and
the ingestion cache.

## 4. Checkpoint and termination behavior

- Live output is written directly beneath the shared Git checkout at
  `/state/four_pass_ingestion` on the PVC.
- Deferred retry counts are persisted in each model output root. A case becomes
  terminal after `DEFERRED_MAX_ATTEMPTS` retries in total, including across pod
  restarts.
- A periodic Git commit and push runs every `HF_SYNC_INTERVAL_SECONDS`
  (default 900). Model runners share a repository lock.
- On natural exit or a handled `SIGTERM`, the runner waits for any active
  periodic checkpoint, performs a final commit/push, and sends email.
- An abrupt node loss or `SIGKILL` cannot run an exit handler. In that case the
  Git checkout and last pushed commit remain available, but no email can be
  guaranteed.
- The first Git-backed run clones the Hugging Face dataset, merges the old
  `/state/hf-upload*` roots, commits any differences, and records a migration
  marker only after the push succeeds. The old roots remain untouched as
  recovery copies.

To request graceful termination and give the final upload/email handler time:

```bash
kubectl -n ecepxie delete job tree-ingestion-locomo-multi
```

The pod has a five-minute termination grace period. The PVC is never deleted by
this manifest.

## 5. Group-resolution capacity configuration

Pass 4 group resolution requires two model capacity parameters that must be supplied explicitly; neither is inferred from the other:

- `--model-output-limit`: Maximum output tokens the model supports. The effective output ceiling is `min(32_768, model_output_limit)`.
- `--model-context-limit`: Maximum context tokens the model supports. The effective context ceiling is `min(65_536, model_context_limit)`.

Both limits are required parameters and are independently fingerprinted for cache invalidation. If either limit is insufficient for a group's required budget, the stage raises before any provider call is made.
