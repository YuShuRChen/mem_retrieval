# Gemma recovery on Kaggle

This directory begins with a non-mutating deployment canary for the exact
Gemma checkpoint used by the frozen corpus:

`google/gemma-4-31B-it-qat-w4a16-ct`

The canary only checks whether Kaggle's two T4 GPUs can load the checkpoint and
produce valid JSON through an OpenAI-compatible vLLM endpoint. It does not run
ingestion, alter local corpus data, or push to Hugging Face.

## Kaggle setup

1. Create a **private** Kaggle notebook or Python script.
2. Enable **Internet** and select **GPU T4 x2**.
3. In Kaggle's Add-ons > Secrets panel, add a secret named `HF_TOKEN` using the
   read-only Hugging Face token. Do not put the write token in Kaggle.
4. Upload `gemma_qat_canary.py`, or clone this repository and run:

   ```bash
   python deploy/ingestion/kaggle/gemma_qat_canary.py
   ```

The first run downloads roughly 20 GiB of model weights into ephemeral Kaggle
scratch storage. Model download and vLLM initialization may take 20-40 minutes.

## Pass condition

The script must produce:

- `/kaggle/working/gemma_qat_canary_result.json` with `"status": "passed"`;
- valid JSON from the model with thinking disabled; and
- no remote writes.

If vLLM fails, inspect
`/kaggle/working/gemma_qat_canary_vllm.log`. Do not proceed to ingestion until
the exact checkpoint loads and the JSON canary passes.

## After the canary

The next stage will replay one recovery case from interaction 1 into a new,
isolated output directory. Only after that case passes source-coverage and
manifest validation should all 13 cases be replayed. Publishing remains a
separate, manual step.
