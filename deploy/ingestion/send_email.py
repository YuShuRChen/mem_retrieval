#!/usr/bin/env python3
"""Send an ingestion progress or completion notification over SMTP."""

from __future__ import annotations

import argparse
import html
import os
import smtplib
import socket
import ssl
from pathlib import Path
from email.message import EmailMessage


REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA_REPO_ROOT = REPOSITORY_ROOT / "data" / "four_pass_ingestion"


def required_environment(name: str) -> str:
    value = os.environ.get(name, "").strip()
    if not value:
        raise ValueError(f"{name} is required")
    return value


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--status",
        required=True,
        choices=("SUCCESS", "ERROR", "PROGRESS"),
    )
    parser.add_argument("--exit-code", required=True)
    parser.add_argument("--started-at", required=True)
    parser.add_argument("--finished-at", required=True)
    parser.add_argument("--detail", required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    host = required_environment("SMTP_HOST")
    recipients = [
        address.strip()
        for address in required_environment("EMAIL_TO").split(",")
        if address.strip()
    ]
    if not recipients:
        raise ValueError("EMAIL_TO must contain at least one address")

    security = os.environ.get("SMTP_SECURITY", "starttls").strip().lower()
    if security not in {"starttls", "ssl", "plain"}:
        raise ValueError("SMTP_SECURITY must be starttls, ssl, or plain")
    default_port = 465 if security == "ssl" else 587
    port = int(os.environ.get("SMTP_PORT", str(default_port)))
    username = os.environ.get("SMTP_USERNAME", "").strip()
    password = os.environ.get("SMTP_PASSWORD", "")
    sender = os.environ.get("EMAIL_FROM", username).strip()
    if not sender:
        raise ValueError("EMAIL_FROM is required when SMTP_USERNAME is empty")
    if username and not password:
        raise ValueError("SMTP_PASSWORD is required when SMTP_USERNAME is set")

    prefix = os.environ.get("EMAIL_SUBJECT_PREFIX", "[Ingestion]")
    job_name = os.environ.get("JOB_NAME", "tree-ingestion-runner")
    namespace = os.environ.get("POD_NAMESPACE", "unknown")
    pod_name = os.environ.get("POD_NAME", socket.gethostname())
    benchmark = os.environ.get("BENCHMARK", "unknown")
    provider = os.environ.get("PROVIDER", "unknown")
    model = os.environ.get("MODEL", "unknown")
    output_root = os.environ.get("OUTPUT_ROOT") or (
        os.environ.get("DATA_REPO_ROOT", str(DEFAULT_DATA_REPO_ROOT))
        + "/"
        + os.environ.get("OUTPUT_RELATIVE_ROOT", "unknown")
    )
    dataset_repo = os.environ.get("HF_DATASET_REPO", "unknown")

    plain_body = "\n".join(
        (
            f"Status: {args.status}",
            f"Exit code: {args.exit_code}",
            "Detail:",
            args.detail,
            "",
            f"Started: {args.started_at}",
            f"Finished: {args.finished_at}",
            f"Job: {namespace}/{job_name}",
            f"Pod: {pod_name}",
            f"Benchmark: {benchmark}",
            f"Provider/model: {provider}/{model}",
            f"Output: {output_root}",
            f"Hugging Face dataset: https://huggingface.co/datasets/{dataset_repo}",
        )
    )

    message = EmailMessage()
    message["Subject"] = f"{prefix} {args.status}: {benchmark}/{model}"
    message["From"] = sender
    message["To"] = ", ".join(recipients)
    message.set_content(plain_body)
    message.add_alternative(
        (
            "<html><body>"
            '<pre style="font-family: ui-monospace, SFMono-Regular, '
            'Menlo, Consolas, monospace; white-space: pre;">'
            f"{html.escape(plain_body)}"
            "</pre></body></html>"
        ),
        subtype="html",
    )

    context = ssl.create_default_context()
    if security == "ssl":
        client: smtplib.SMTP = smtplib.SMTP_SSL(
            host, port, timeout=30, context=context
        )
    else:
        client = smtplib.SMTP(host, port, timeout=30)

    with client:
        if security == "starttls":
            client.starttls(context=context)
        if username:
            client.login(username, password)
        client.send_message(message)


if __name__ == "__main__":
    main()
