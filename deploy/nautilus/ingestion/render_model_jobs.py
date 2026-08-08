#!/usr/bin/env python3
"""Render isolated model variants of the validated ingestion Job."""

from __future__ import annotations

import argparse
import copy
import re
from pathlib import Path
from typing import Any

import yaml


BASE_MANIFEST = Path(__file__).with_name("deployment.yaml")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "models",
        nargs="+",
        help="OpenAI-compatible model aliases to render",
    )
    return parser.parse_args()


def kubernetes_name(value: str) -> str:
    name = re.sub(r"[^a-z0-9-]+", "-", value.lower()).strip("-")
    if not name or len(name) > 63:
        raise ValueError(f"Model does not produce a valid Job suffix: {value!r}")
    return name


def set_environment(job: dict[str, Any], name: str, value: str) -> None:
    container = job["spec"]["template"]["spec"]["containers"][0]
    for entry in container["env"]:
        if entry["name"] == name:
            entry.clear()
            entry.update({"name": name, "value": value})
            return
    raise KeyError(f"Base manifest is missing environment variable {name}")


def render_job(base: dict[str, Any], model: str) -> dict[str, Any]:
    job = copy.deepcopy(base)
    suffix = kubernetes_name(model)
    job_name = f"tree-ingestion-locomo-{suffix}"
    if len(job_name) > 63:
        raise ValueError(f"Rendered Job name is too long: {job_name}")

    job["metadata"]["name"] = job_name
    set_environment(job, "JOB_NAME", job_name)
    set_environment(job, "MODEL", model)
    set_environment(job, "HF_UPLOAD_ROOT", f"/state/hf-upload-{suffix}")
    set_environment(
        job,
        "OUTPUT_RELATIVE_ROOT",
        f"locomo/locomo10/tag_graph/openai/{model}",
    )
    return job


def main() -> None:
    args = parse_args()
    base = yaml.safe_load(BASE_MANIFEST.read_text(encoding="utf-8"))
    rendered = [render_job(base, model) for model in args.models]
    print(yaml.safe_dump_all(rendered, sort_keys=False), end="")


if __name__ == "__main__":
    main()
