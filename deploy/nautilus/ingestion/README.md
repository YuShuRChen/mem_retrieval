# Continuous Ingestion Runner on NRP Nautilus

This deployment runs `src.evaluations.ingest_benchmark` continuously on a **CPU-only Pod** in the `ecepxie` namespace on NRP Nautilus.

Because it requests **0 GPUs**, it is **not subject to the 6-hour GPU time limit** and will run continuously until completed. Generated data (`data/`) is automatically uploaded to Hugging Face Dataset:
👉 [https://huggingface.co/datasets/TGMR/four_pass_ingestion](https://huggingface.co/datasets/TGMR/four_pass_ingestion)

---

## 1. Create Secret (One-time Setup)

Create the required secret in the `ecepxie` namespace with your Hugging Face Access Token (and API keys if using commercial providers):

```bash
kubectl -n ecepxie create secret generic tree-ingestion-secrets \
  --from-literal=HF_TOKEN="hf_your_write_token_here" \
  --from-literal=OPENAI_API_KEY="your_openai_key_here"
```

*(If using the private vLLM endpoint `tree-qwen3-small-vllm` on Nautilus, `OPENAI_API_KEY` is set to `EMPTY` by default inside `deployment.yaml`).*

---

## 2. Validate & Apply Deployment

Dry-run validation:
```bash
kubectl apply --dry-run=client -f deploy/nautilus/ingestion/deployment.yaml
```

Apply deployment to Nautilus:
```bash
kubectl apply -f deploy/nautilus/ingestion/deployment.yaml
```

---

## 3. Monitor Logs & Progress

Check pod status:
```bash
kubectl -n ecepxie get pods -l app.kubernetes.io/name=tree-ingestion-runner
```

Stream live runner logs:
```bash
kubectl -n ecepxie logs -f deployment/tree-ingestion-runner
```

---

## 4. Cleanup / Stop Ingestion

To stop the runner when ingestion is complete:
```bash
kubectl -n ecepxie delete deployment tree-ingestion-runner
```
*(Your persistent storage PVC `ysc-storage-claim` and Hugging Face uploaded dataset remain intact).*
