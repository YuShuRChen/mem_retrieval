"""Provenance for source records explicitly excluded by an adapter policy."""

from __future__ import annotations

import hashlib
import json
from typing import Mapping, Sequence

from src.ingestion.contracts import IngestionTurnInput


SOURCE_EXCLUSION_SCHEMA_VERSION = "audited_source_exclusion_v1"


def _source_hash(messages: list[dict], indices: list[int]) -> str:
    payload = json.dumps(
        {"messages": messages, "source_message_indices": indices},
        ensure_ascii=False, sort_keys=True, separators=(",", ":"),
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def build_source_exclusion(
    *, policy_version: str, reason: str,
    messages: Sequence[Mapping[str, str]], source_message_indices: Sequence[int],
) -> dict:
    snapshot = [dict(message) for message in messages]
    indices = list(source_message_indices)
    record = {
        "schema_version": SOURCE_EXCLUSION_SCHEMA_VERSION,
        "policy_version": policy_version,
        "reason": reason,
        "status": "success_empty",
        "messages": snapshot,
        "source_message_indices": indices,
        "source_hash": _source_hash(snapshot, indices),
    }
    validate_source_exclusion(record)
    return record


def validate_source_exclusion(record: Mapping) -> None:
    keys = {
        "schema_version", "policy_version", "reason", "status", "messages",
        "source_message_indices", "source_hash",
    }
    if not isinstance(record, Mapping) or set(record) != keys:
        raise ValueError("Invalid source exclusion fields")
    if record["schema_version"] != SOURCE_EXCLUSION_SCHEMA_VERSION:
        raise ValueError("Unsupported source exclusion schema")
    if record["status"] != "success_empty":
        raise ValueError("Source exclusion must have success_empty status")
    for key in ("policy_version", "reason"):
        if not isinstance(record[key], str) or not record[key].strip():
            raise ValueError(f"Source exclusion {key} must be nonempty")
    messages = record["messages"]
    indices = record["source_message_indices"]
    if not isinstance(messages, list) or not messages:
        raise ValueError("Source exclusion must preserve source messages")
    if (
        not isinstance(indices, list) or len(indices) != len(messages)
        or any(type(index) is not int or index < 0 for index in indices)
        or indices != sorted(set(indices))
    ):
        raise ValueError("Invalid source exclusion message indices")
    for message in messages:
        if (
            not isinstance(message, dict) or set(message) != {"role", "content"}
            or message["role"] not in ("user", "assistant")
            or not isinstance(message["content"], str) or not message["content"].strip()
        ):
            raise ValueError("Invalid source exclusion message snapshot")
    if record["source_hash"] != _source_hash(messages, indices):
        raise ValueError("Source exclusion hash does not match its snapshot")


def source_exclusion_for_turn(turn: IngestionTurnInput) -> Mapping | None:
    record = getattr(turn, "metadata", {}).get("source_exclusion")
    if record is None:
        return None
    validate_source_exclusion(record)
    messages = [{"role": m.role, "content": m.content} for m in turn.messages]
    if (
        record["messages"] != messages
        or record["source_message_indices"]
        != list(turn.metadata.get("source_message_indices", ()))
        or turn.metadata.get("has_answer")
    ):
        raise ValueError("Source exclusion does not match the current turn")
    return record
