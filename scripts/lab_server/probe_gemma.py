#!/usr/bin/env python3
"""Watch the NRP `gemma` replica and report when it becomes usable again.

Background, as of 2026-08-03: `gemma` on NRP generates at roughly 4.9 s/token.
An 8-token request took 39.4s and returned no content; 512-token requests time
out at 120s regardless of reasoning_effort or enable_thinking, so no client-side
setting recovers it. The core134 gemma run was producing 0.7 notes/min against
that replica and was stopped.

Rather than retesting by hand, this probes on an interval and prints a clear
marker once two consecutive probes come back healthy, at which point the gemma
extraction can be restarted with:

    MODELS="gemma" nohup bash scripts/lab_server/run_core134_unified_prompts.sh \
      >> logs/core134_unified.log 2>&1 &

Usage: nohup .venv310/bin/python3 scripts/lab_server/probe_gemma.py \
         >> logs/probe_gemma.log 2>&1 &
"""
from __future__ import annotations

import os
import re
import sys
import time
from datetime import datetime
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
MODEL = os.environ.get("PROBE_MODEL", "gemma")
INTERVAL = float(os.environ.get("PROBE_INTERVAL", 600))
TIMEOUT = float(os.environ.get("PROBE_TIMEOUT", 60))
# Healthy enough to be worth restarting a 134-case run: qwen3-small answers the
# real extraction prompt in about 8s, so anything past 30s on a 64-token probe
# would not finish core134 in reasonable time.
HEALTHY_SECONDS = float(os.environ.get("PROBE_HEALTHY_SECONDS", 30))
NEEDED_STREAK = 2


def log(msg: str) -> None:
    print(f"[{datetime.now():%Y-%m-%d %H:%M:%S}] {msg}", flush=True)


def load_env() -> None:
    """Mirror ingest_benchmark's loader: fill in .env without overriding exports."""
    path = REPO / ".env"
    if not path.exists():
        return
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", key):
            continue
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
            value = value[1:-1]
        os.environ.setdefault(key, value)


def main() -> int:
    load_env()
    sys.path.insert(0, str(REPO))
    from src.evaluations.ingest_benchmark import environment_api_keys
    from openai import OpenAI

    keys = environment_api_keys("openai")
    if not keys:
        log("FATAL: no API keys resolved")
        return 1

    log(f"probing {MODEL} every {INTERVAL:g}s "
        f"(healthy = reply under {HEALTHY_SECONDS:g}s, {NEEDED_STREAK} in a row)")

    streak = 0
    attempt = 0
    while True:
        attempt += 1
        # Rotate keys so one throttled key cannot masquerade as a dead replica.
        client = OpenAI(base_url="https://ellm.nrp-nautilus.io/v1",
                        api_key=keys[attempt % len(keys)],
                        timeout=TIMEOUT, max_retries=0)
        started = time.time()
        try:
            # max_tokens must clear the reasoning block or the probe lies. NRP
            # serves gemma as google/gemma-4-31B-it-qat-w4a16-ct, which emits
            # about 877 characters of reasoning before any content. An earlier
            # version of this probe asked for 64 tokens, saw them entirely
            # consumed by that reasoning, and reported "empty content" for hours
            # while the model was in fact answering the real extraction prompt in
            # 3.3s.
            resp = client.chat.completions.create(
                model=MODEL, max_tokens=1024, temperature=0.0,
                messages=[{"role": "user", "content": "List three tips for better sleep."}],
            )
            elapsed = time.time() - started
            content = resp.choices[0].message.content or ""
            if content and elapsed <= HEALTHY_SECONDS:
                streak += 1
                log(f"ok    {elapsed:6.1f}s  {len(content)} chars  (streak {streak}/{NEEDED_STREAK})")
                if streak >= NEEDED_STREAK:
                    log("=" * 62)
                    log(f"{MODEL} LOOKS HEALTHY AGAIN — safe to restart the extraction")
                    log("=" * 62)
                    return 0
            else:
                streak = 0
                why = "empty content" if not content else f"slow ({elapsed:.1f}s)"
                log(f"unfit {elapsed:6.1f}s  {why}")
        except Exception as exc:  # noqa: BLE001 - any failure means "still down"
            streak = 0
            log(f"down  {time.time() - started:6.1f}s  {type(exc).__name__}")
        time.sleep(INTERVAL)


if __name__ == "__main__":
    raise SystemExit(main())
