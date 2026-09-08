# Nautilus ingestion operator runbook

This is the copy-paste runbook for launching, monitoring, stopping, and
resuming an ingestion Job. It deliberately does not depend on a particular
Job name, run ID, branch, model set, or output root.

The authoritative experiment settings are in the YAML named by
`RUN_CONFIG_PATH` in `deployment.yaml`; Kubernetes and repository settings are
also in `deployment.yaml`. Do not change a value in one place while assuming
that it changes the other.

## Before every new experiment

From the repository root, set the manifest once. The next commands derive the
namespace and Job name from that manifest, so do not replace them with a
previous Job name copied from an old run.

```bash
MANIFEST=deploy/nautilus/ingestion/deployment.yaml
JOB_JSON="$(kubectl create --dry-run=client --validate=false -o json -f "$MANIFEST")"
NAMESPACE="$(printf '%s' "$JOB_JSON" | python3 -c 'import json, sys; print(json.load(sys.stdin)["metadata"]["namespace"])')"
JOB_NAME="$(printf '%s' "$JOB_JSON" | python3 -c 'import json, sys; print(json.load(sys.stdin)["metadata"]["name"])')"
printf 'namespace=%s\njob=%s\n' "$NAMESPACE" "$JOB_NAME"
```

If the printed namespace or Job name is not the intended one, stop and edit
`deployment.yaml`. In particular, review all of these together:

- `metadata.name` and the `JOB_NAME` environment variable;
- `SOURCE_REVISION` (a pushed branch or tag the Pod can clone; the checked-in
  `ingestion-v6-concurrent-8` tag preserves the v6 ingestion identity);
- `DATA_REPO_BRANCH`, `DATA_REPO_ROOT`, `DATA_REPO_LOCK_FILE`, and
  `INGESTION_RUNS_ROOT` (a coherent, exclusive output/resume identity);
- `RUN_CONFIG_PATH` and the selected benchmarks/models and limits in that file;
- `output_relative_base` (use a new safe output subtree after a semantic prompt
  or pipeline-version change);
- checkpoint and progress-email intervals.

Never launch two Jobs that write the same `DATA_REPO_ROOT`. A Git checkpoint
lock serializes commits; it does not make two concurrent writers safe.

Confirm the working source is committed and pushed. The Pod clones the remote
revision, not uncommitted local changes.

```bash
git status --short
git log -1 --oneline
git fetch origin
git log -1 --oneline origin/main
python deploy/nautilus/ingestion/run_matrix.py \
  --config deploy/nautilus/ingestion/run-config-longmemeval.yaml \
  --validate-only
```

`--validate-only` deliberately needs neither the prepared dataset nor API-key
Secrets. A real launch checks both.

## Validate the cluster object

These commands validate the Job without creating it. They never print Secret
contents.

```bash
kubectl config current-context
kubectl auth can-i create jobs.batch -n "$NAMESPACE"
kubectl auth can-i get pods -n "$NAMESPACE"
kubectl auth can-i get pods/log -n "$NAMESPACE"
kubectl -n "$NAMESPACE" get pvc ysc-storage-claim
kubectl apply --dry-run=client -f "$MANIFEST"
kubectl apply --dry-run=server -f "$MANIFEST"
kubectl -n "$NAMESPACE" get secret \
  tree-ingestion-github tree-ingestion-huggingface tree-ingestion-secrets
kubectl -n "$NAMESPACE" get jobs \
  -l app.kubernetes.io/name=tree-ingestion-runner
```

The final two commands confirm that required Secret *objects* and other
ingestion Jobs exist. Do **not** use `kubectl get secret ... -o yaml`,
`describe secret`, or `kubectl exec ... printenv`: those can expose credentials.

## Launch a new Job

Kubernetes Job Pod templates are immutable. Reusing a Job name therefore means
deleting the old Job object first. This does not delete the PVC or Hugging Face
output, but it does terminate an active run, so run it only for the Job named
above after confirming it is safe to replace.

```bash
kubectl -n "$NAMESPACE" delete job "$JOB_NAME" \
  --ignore-not-found --wait=true
kubectl apply -f "$MANIFEST"
kubectl -n "$NAMESPACE" get job "$JOB_NAME" -o wide
kubectl -n "$NAMESPACE" get pods -l "job-name=$JOB_NAME" -o wide
```

Wait for bootstrap and follow the supervisor log:

```bash
kubectl -n "$NAMESPACE" wait --for=condition=Ready pod \
  -l "job-name=$JOB_NAME" --timeout=15m
kubectl -n "$NAMESPACE" logs -f "job/$JOB_NAME"
```

If the Pod completes before becoming Ready, inspect its logs and Job status
instead of repeatedly recreating it.

## Find the Pod and current run ID

Set these in every new terminal. `POD_NAME` identifies the live Kubernetes
container. `RUN_ID` identifies one supervisor launch under the persistent PVC;
it changes on every Job launch, including a resume.

```bash
POD_NAME="$(kubectl -n "$NAMESPACE" get pods \
  -l "job-name=$JOB_NAME" \
  -o jsonpath='{.items[0].metadata.name}')"
printf 'pod=%s\n' "$POD_NAME"

RUNS_ROOT="$(kubectl -n "$NAMESPACE" exec "$POD_NAME" -- sh -c \
  'printf %s "$INGESTION_RUNS_ROOT"')"
kubectl -n "$NAMESPACE" exec "$POD_NAME" -- sh -c \
  'find "$INGESTION_RUNS_ROOT" -mindepth 1 -maxdepth 1 -type d -printf "%f\\n" | sort'
```

Copy the relevant ID from the last command, normally the newest timestamped
directory, then set it explicitly:

```bash
RUN_ID='<run-id printed above>'
```

Do not assume an old run ID is the current run just because it shares the same
dataset output root.

## Check progress from structured status

Status JSON, not logs, is the source of truth. This prints compact task
counters for the chosen run without exposing provider credentials. The `-i`
passes the small Python program on standard input; it does not reveal container
environment variables.

```bash
kubectl -n "$NAMESPACE" exec -i "$POD_NAME" -- python - "$RUN_ID" <<'PY'
import json, pathlib, os, sys
root = pathlib.Path(os.environ["INGESTION_RUNS_ROOT"]) / sys.argv[1]
for path in sorted((root / "status").glob("*.json")):
    state = json.loads(path.read_text())
    keys = ("status", "selected", "started", "succeeded", "failed", "in_progress", "active_workers", "deferred", "finished", "request_limiter", "updated_at")
    print(path.stem, *(f"{key}={state.get(key)}" for key in keys))
PY
```

For the phase, allocated and busy case-worker counts, live provider-request count, next checkpoint/email times, and
per-benchmark summary, read the supervisor state:

```bash
kubectl -n "$NAMESPACE" exec "$POD_NAME" -- sh -c \
  'cat "$INGESTION_RUNS_ROOT/$1/supervisor-status.json"' sh "$RUN_ID"
```

Interpret the case counters as follows:

- `selected`: cases selected for this task.
- `started`: distinct cases entered processing in this **launch**; retries do
  not increase it.
- `succeeded` and `failed`: terminal case outcomes.
- `in_progress`: worker activity at the instant status was written.
- `request_limiter.active_requests`: requests currently in flight to the provider;
  unlike `in_progress`, this excludes case workers waiting for the limiter.
- `deferred`: cases awaiting a deferred retry.
- `finished`: `succeeded + failed`.

On a compatible resume, an already-complete case is selected and successful but
need not count as `started` in the new launch. That is expected.

Useful read-only checks:

```bash
kubectl -n "$NAMESPACE" get job "$JOB_NAME" -o wide
kubectl -n "$NAMESPACE" get pod "$POD_NAME" -o wide
kubectl -n "$NAMESPACE" logs "job/$JOB_NAME" --tail=200
kubectl -n "$NAMESPACE" get events --sort-by=.metadata.creationTimestamp
```

For a human-readable task-log tail, use the explicit run ID:

```bash
kubectl -n "$NAMESPACE" exec "$POD_NAME" -- sh -c \
  'tail -n 100 "$INGESTION_RUNS_ROOT/$1/logs/"*.log' sh "$RUN_ID"
```

## Completion, failure, and email

Watch for either terminal Job condition. Stop the watch with `Ctrl-C` after
the Job shows `Complete` or `Failed`:

```bash
kubectl -n "$NAMESPACE" get job "$JOB_NAME" --watch
kubectl -n "$NAMESPACE" get job "$JOB_NAME" -o wide
kubectl -n "$NAMESPACE" logs "job/$JOB_NAME" --tail=300
```

With `email_required: true`, the supervisor sends one aggregate dashboard at
the interval in the selected run config, followed by one final aggregate email.
Progress dashboards include one row per active worker with its current case
and ingestion-stage detail, plus each model's limiter utilization. The frozen
source revision in the deployed Job controls the actual interval; a local,
uncommitted YAML edit does not change a running Job.

A failed Job can still have valid, checkpointed successful output. Determine
what failed from the selected run's status JSON and the final supervisor log;
do not infer it from historical logs or old manifests.

## Stop and resume safely

To stop the active Job, terminate exactly the derived Job name:

```bash
kubectl -n "$NAMESPACE" delete job "$JOB_NAME" --wait=true
```

The supervisor handles `SIGTERM`, terminates any in-flight checkpoint process
group, allows worker process groups to shut down, and does not start a new final
checkpoint during termination. Do not delete the
PVC as ordinary cleanup.

To resume, retain the same compatible source/configuration/output identity and
launch the same manifest again. If prompts, pipeline version, model identity,
selected cases, or output root semantics changed, use a new output root instead
of forcing a resume.

## If something looks wrong

1. Check Job/Pod state, events, and the last 200 supervisor-log lines.
2. Read `supervisor-status.json` and each current task status file for the
   explicit failure reason and failed case IDs.
3. Check whether a checkpoint completed, without printing tokens or Secret
   data:

   ```bash
   kubectl -n "$NAMESPACE" exec "$POD_NAME" -- sh -c \
     'git -C "$DATA_REPO_ROOT" status --short'
   ```

4. Do not recreate the Job until you know whether it is still running, a
   compatible resume is safe, and no other Job writes the same output root.

For configuration, data-path, and benchmark-specific background, see
[`README.md`](README.md).
