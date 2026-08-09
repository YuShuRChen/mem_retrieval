# LoCoMo ingestion on NRP Nautilus

This bundle runs LoCoMo four-pass ingestion as a one-shot, CPU-only
Kubernetes `Job` in the `ecepxie` namespace. The pod orchestrates requests to
the OpenAI-compatible Nautilus API; it does not host a model or request a GPU.

Generated files are written to the `ysc-storage-claim` PVC first. While
ingestion runs, the runner uploads a resumable snapshot to the
[`TGMR/four_pass_ingestion`](https://huggingface.co/datasets/TGMR/four_pass_ingestion)
dataset every 15 minutes. It performs one mandatory final upload and then
sends an SMTP email reporting either natural completion or an error.
While any model is still running, the supervisor also sends an hourly progress
email with a dashboard row for every model process.

The uploader uses `hf upload`, not a local `git add -A`. This output can contain
hundreds of thousands of files, and Hugging Face's folder uploader splits the
snapshot into bounded Hub commits, deduplicates uploaded content, and resumes
after interruption. It provides Git-backed dataset history without making the
pod maintain an enormous local Git index.

## 1. Configuration

The checked-in defaults run:

```text
benchmark: locomo
dataset: benchmark/locomo/data/locomo10.json
provider/models: openai/{gemma,qwen3-small,gpt-oss}
outputs: locomo/locomo10/tag_graph/openai/<model>
limit: 10
workers: 1 per API key
```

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

Hugging Face uploads similarly use the dedicated Secret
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

The Job installs dependencies once and starts three ingestion processes in one
pod. Each process receives its own model identity, output directory, periodic
checkpoint loop, and completion/error email. A shared file lock serializes
Hugging Face uploads so concurrent processes cannot race Hub commits. The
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

- Live output is written beneath a model-specific upload root on the PVC:
  `/state/hf-upload` for Gemma and `/state/hf-upload-<model>` for the other
  models.
- A periodic Hub snapshot runs every `HF_SYNC_INTERVAL_SECONDS` (default 900).
- On natural exit or a handled `SIGTERM`, the runner waits for any active
  periodic upload, performs a final upload, and sends email.
- An abrupt node loss or `SIGKILL` cannot run an exit handler. In that case the
  PVC and last periodic Hub snapshot remain available, but no email can be
  guaranteed.
- The first new run copies output from the old `/state/locomo/...` layout
  when needed. It leaves the old directory untouched as a recovery copy.

To request graceful termination and give the final upload/email handler time:

```bash
kubectl -n ecepxie delete job tree-ingestion-locomo-multi
```

The pod has a five-minute termination grace period. The PVC is never deleted by
this manifest.
