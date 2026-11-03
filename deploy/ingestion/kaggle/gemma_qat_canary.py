"""Kaggle 2xT4 load-and-generation canary for the frozen Gemma checkpoint.

This script deliberately performs no ingestion and has no write path to the
Hugging Face dataset.  It answers only the first deployment question: can the
exact checkpoint used by the Gemma corpus load on Kaggle's two T4 GPUs and
produce valid JSON with thinking disabled?
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from urllib.error import URLError
from urllib.request import urlopen


MODEL_ID = "google/gemma-4-31B-it-qat-w4a16-ct"
SERVED_MODEL_NAME = "gemma"
VLLM_VERSION = "0.17.0"
PORT = 8000
WORKING_DIR = Path("/kaggle/working")
SCRATCH_DIR = Path("/kaggle/temp/taggraph-gemma-canary")
LOG_PATH = WORKING_DIR / "gemma_qat_canary_vllm.log"
RESULT_PATH = WORKING_DIR / "gemma_qat_canary_result.json"


def run(*args: str, check: bool = True) -> subprocess.CompletedProcess[str]:
    print("+", " ".join(args), flush=True)
    return subprocess.run(args, check=check, text=True)


def require_kaggle() -> None:
    if not Path("/kaggle").is_dir():
        raise RuntimeError("Run this canary inside a Kaggle notebook or script.")


def load_read_token() -> None:
    """Load the read-only Hub token without printing or persisting it."""
    try:
        from kaggle_secrets import UserSecretsClient
    except ImportError as error:
        raise RuntimeError(
            "Kaggle secrets are unavailable. Add a private secret named "
            "HF_TOKEN containing the read-only Hugging Face token."
        ) from error

    token = UserSecretsClient().get_secret("HF_TOKEN")
    if not token or not token.startswith("hf_"):
        raise RuntimeError("The Kaggle HF_TOKEN secret is missing or malformed.")
    os.environ["HF_TOKEN"] = token
    os.environ["HUGGING_FACE_HUB_TOKEN"] = token


def gpu_inventory() -> str:
    result = subprocess.run(
        [
            "nvidia-smi",
            "--query-gpu=index,name,memory.total,compute_cap",
            "--format=csv,noheader",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    lines = [line.strip() for line in result.stdout.splitlines() if line.strip()]
    if len(lines) != 2:
        raise RuntimeError(
            f"Expected Kaggle GPU T4 x2, but found {len(lines)} GPU(s): {lines}"
        )
    print("GPU inventory:", *lines, sep="\n  ", flush=True)
    return "\n".join(lines)


def install_vllm() -> None:
    run(
        sys.executable,
        "-m",
        "pip",
        "install",
        "--quiet",
        f"vllm=={VLLM_VERSION}",
        "openai>=1.68",
    )


def wait_for_server(process: subprocess.Popen[str], timeout_seconds: int = 2400) -> None:
    deadline = time.monotonic() + timeout_seconds
    endpoint = f"http://127.0.0.1:{PORT}/v1/models"
    while time.monotonic() < deadline:
        if process.poll() is not None:
            tail = ""
            if LOG_PATH.exists():
                tail = "\n".join(LOG_PATH.read_text(errors="replace").splitlines()[-120:])
            raise RuntimeError(
                f"vLLM exited with code {process.returncode}. Log tail:\n{tail}"
            )
        try:
            with urlopen(endpoint, timeout=5) as response:
                if response.status == 200:
                    print("vLLM is ready.", flush=True)
                    return
        except (URLError, TimeoutError):
            pass
        time.sleep(10)
    raise TimeoutError(f"vLLM did not become ready within {timeout_seconds} seconds.")


def start_vllm() -> tuple[subprocess.Popen[str], object]:
    SCRATCH_DIR.mkdir(parents=True, exist_ok=True)
    os.environ["HF_HOME"] = str(SCRATCH_DIR / "huggingface")
    os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

    command = [
        sys.executable,
        "-m",
        "vllm.entrypoints.openai.api_server",
        "--model",
        MODEL_ID,
        "--served-model-name",
        SERVED_MODEL_NAME,
        "--host",
        "127.0.0.1",
        "--port",
        str(PORT),
        "--tensor-parallel-size",
        "2",
        "--dtype",
        "half",
        "--max-model-len",
        "32768",
        "--max-num-seqs",
        "1",
        "--max-num-batched-tokens",
        "2048",
        "--enable-chunked-prefill",
        "--gpu-memory-utilization",
        "0.90",
        "--language-model-only",
        "--enforce-eager",
        "--generation-config",
        "vllm",
        "--default-chat-template-kwargs",
        '{"enable_thinking":false}',
    ]
    log_handle = LOG_PATH.open("w", encoding="utf-8")
    print("Starting vLLM; model download and initialization may take 20-40 minutes.")
    process = subprocess.Popen(
        command,
        stdout=log_handle,
        stderr=subprocess.STDOUT,
        text=True,
        start_new_session=True,
    )
    return process, log_handle


def generate_canary() -> dict[str, object]:
    from openai import OpenAI

    client = OpenAI(base_url=f"http://127.0.0.1:{PORT}/v1", api_key="EMPTY")
    response = client.chat.completions.create(
        model=SERVED_MODEL_NAME,
        messages=[
            {
                "role": "user",
                "content": (
                    "Return exactly one JSON object with these fields: "
                    '"status" set to "ok", "model_family" set to "gemma-4", '
                    'and "thinking_disabled" set to true. Do not add commentary.'
                ),
            }
        ],
        temperature=0.0,
        max_tokens=256,
        response_format={"type": "json_object"},
        extra_body={"chat_template_kwargs": {"enable_thinking": False}},
    )
    text = response.choices[0].message.content or ""
    parsed = json.loads(text)
    expected = {
        "status": "ok",
        "model_family": "gemma-4",
        "thinking_disabled": True,
    }
    if parsed != expected:
        raise RuntimeError(f"Unexpected canary JSON: {parsed!r}")
    usage = response.usage
    return {
        "response": parsed,
        "prompt_tokens": getattr(usage, "prompt_tokens", None),
        "completion_tokens": getattr(usage, "completion_tokens", None),
        "provider_model": response.model,
    }


def main() -> None:
    require_kaggle()
    load_read_token()
    inventory = gpu_inventory()
    disk = shutil.disk_usage("/kaggle/temp")
    print(f"Kaggle scratch free space: {disk.free / (1024**3):.1f} GiB", flush=True)
    install_vllm()
    process, log_handle = start_vllm()
    try:
        wait_for_server(process)
        result = generate_canary()
        payload = {
            "status": "passed",
            "checkpoint": MODEL_ID,
            "vllm_version": VLLM_VERSION,
            "gpu_inventory": inventory,
            "max_model_len": 32768,
            "tensor_parallel_size": 2,
            "dtype": "float16",
            "remote_writes": False,
            **result,
        }
        RESULT_PATH.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(payload, indent=2), flush=True)
        print(f"Canary passed. Result: {RESULT_PATH}", flush=True)
    finally:
        process.terminate()
        try:
            process.wait(timeout=60)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=30)
        log_handle.close()


if __name__ == "__main__":
    main()
