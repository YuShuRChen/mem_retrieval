# Private qwen3-small on NRP Nautilus

This deployment runs the same native BF16 checkpoint behind NRP's managed
`qwen3-small` alias while deliberately limiting the context window for the
short ingestion prompts in this repository.

It creates only three private resources in the `ecepxie` namespace:

- `tree-qwen3-small-model-cache`: a dedicated 100 GiB model-weight cache;
- `tree-qwen3-small-vllm`: a one-A100 StatefulSet;
- `tree-qwen3-small-vllm`: a private ClusterIP Service on port 8000.

It does not create an Ingress, upload benchmark data, or mount the local
ingestion output. The model is reached through an authenticated Kubernetes
tunnel, while all benchmark input, notes, caches, logs, and progress remain on
the local computer.

## Validate without changing the cluster

```bash
kubectl apply --dry-run=client -f deploy/nautilus/qwen3-small/model.yaml
```

## Apply

```bash
kubectl apply -f deploy/nautilus/qwen3-small/model.yaml
```

The first startup downloads the model and may take a while. Inspect it with:

```bash
kubectl -n ecepxie get pod,pvc,service \
  -l app.kubernetes.io/name=tree-qwen3-small-vllm
kubectl -n ecepxie logs -f statefulset/tree-qwen3-small-vllm
```

## Private local connection

Keep the self-reconnecting tunnel running in a separate terminal:

```bash
bash deploy/nautilus/qwen3-small/tunnel.sh
```

The local OpenAI-compatible base URL is then:

```text
http://127.0.0.1:18000/v1
```

The script binds only to `127.0.0.1`, reconnects after ordinary tunnel drops,
and stops with Ctrl-C. No model API token is required because the Service is
not public and `kubectl port-forward` requires authenticated access to the
namespace.

The local port can be changed without editing the script:

```bash
NAUTILUS_MODEL_LOCAL_PORT=18001 \
  bash deploy/nautilus/qwen3-small/tunnel.sh
```

If the laptop sleeps or loses its network connection, in-flight requests may
fail and be handled by the ingestion retry policy. Existing local output is not
lost or moved.

## Resume LongMemEval ingestion

After the tunnel reports `Forwarding from 127.0.0.1:18000`, run ingestion in a
second terminal from the repository root:

```bash
python -m src.evaluations.ingest_benchmark \
  --benchmark longmemeval \
  --dataset benchmark/longmemeval/longmemeval_s_cleaned.json \
  --output-root data/four_pass_ingestion/longmemeval/longmemeval_s_cleaned/tag_graph/openai/qwen3-small \
  --provider openai \
  --model qwen3-small \
  --api-key EMPTY \
  --url http://127.0.0.1:18000/v1 \
  --request-timeout 120 \
  --workers 16 \
  --limit 500 \
  --ingestion-mode four-pass \
  --retry-failed-cases-until-complete
```

Keep `--provider openai`, `--model qwen3-small`, and the existing output root
unchanged so the run resumes the same ingestion identity. The explicit single
`--api-key EMPTY` prevents the numbered managed-service keys in `.env` from
multiplying the worker count; this private endpoint does not validate that
placeholder value.

Switching only the URL and credentials does not invalidate completed notes or
the existing pass cache. The benchmark files and generated output continue to
be read and written locally.

## Cleanup

Deleting the StatefulSet and Service leaves the downloaded model cache intact:

```bash
kubectl -n ecepxie delete statefulset,service tree-qwen3-small-vllm
```

The cache PVC is deleted only with a separate explicit command.
