"""Durable decision audits for TagGraph ingestion."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable
import copy
import hashlib
import json
import os
from pathlib import Path
import re
import tempfile
from typing import Any, Mapping

from src.methods.tag_graph.ingestion.contracts import FOUR_PASS_PIPELINE_VERSION
from src.ingestion.source_artifacts import (
    source_exclusion_for_turn,
    validate_source_exclusion,
)

AUDIT_SCHEMA_VERSION = "canonical_reuse_audit_v1"

ALLOWED_STAGE_STATUSES = {"LIVE", "cache", "skip"}
ALLOWED_STAGE_KEYS = ("user_concepts", "assistant_concepts", "mapping", "pruning")
ALLOWED_OUTCOMES = {
    "exact_existing",
    "exact_proposed",
    "capacity_retained_proposed",
    "isolated_new",
    "reuse_existing",
    "retain_proposed",
}

FORBIDDEN_EMPTY_TAGS: frozenset[str] = frozenset({"n/a", "none", "unknown", ""})
FORBIDDEN_TAG_COMPONENTS: frozenset[str] = frozenset({"n_a", "none", "unknown"})
_TAG_COMPONENT_RE = re.compile(r"^[a-z0-9][a-z0-9_.-]*$")
CANONICAL_ROOT_ALIASES: Mapping[str, str] = {
    "time": "temporal",
}
_GROUP_KEY_RE = re.compile(r"^[0-9a-f]{64}$")
_NOTE_FILENAME_PREFIX_RE = re.compile(r"^(\d{4}-\d{2}-\d{2}-\d{3}-)")


class DecisionAuditError(ValueError):
    """Raised when an audit record or file fails validation or integrity checks."""
    pass


def _note_paths_by_prefix(case_dir: Path) -> dict[str, list[Path]]:
    """Index committed notes with one directory scan.

    Resume validation used to issue one glob per interaction. LongMemEval
    cases contain hundreds of interactions, so repeatedly listing the same
    network-backed directory made preflight quadratic in the case size.
    """

    indexed: dict[str, list[Path]] = {}
    for path in case_dir.glob("*.md"):
        if not path.is_file() or path.name == "ontology.md":
            continue
        match = _NOTE_FILENAME_PREFIX_RE.match(path.name)
        if match is None:
            continue
        indexed.setdefault(match.group(1), []).append(path)
    return indexed


def _validate_tag_path(tag: Any, field_name: str) -> None:
    if not isinstance(tag, str) or len(tag) == 0:
        raise DecisionAuditError(f"{field_name} must be a non-empty string, got {tag!r}")
    if tag != tag.strip():
        raise DecisionAuditError(f"{field_name} '{tag}' has leading or trailing whitespace")
    if tag.casefold() in FORBIDDEN_EMPTY_TAGS:
        raise DecisionAuditError(f"{field_name} '{tag}' is a forbidden placeholder tag")
    if tag.startswith("/") or tag.endswith("/") or "//" in tag or ":" in tag or "#" in tag:
        raise DecisionAuditError(f"{field_name} '{tag}' has malformed tag path syntax")
    parts = tag.split("/")
    if not (1 <= len(parts) <= 6):
        raise DecisionAuditError(f"{field_name} '{tag}' has invalid tag depth (must be 1-6 parts, got {len(parts)})")
    if any(part in FORBIDDEN_TAG_COMPONENTS for part in parts) or (
        len(parts) >= 2 and parts[-2:] == ["n", "a"]
    ):
        raise DecisionAuditError(f"{field_name} '{tag}' contains forbidden tag components")
    for part in parts:
        if not part or not _TAG_COMPONENT_RE.fullmatch(part) or part.endswith(".") or ".." in part:
            raise DecisionAuditError(f"{field_name} '{tag}' is not a valid canonical tag syntax")
    if parts[0] in CANONICAL_ROOT_ALIASES:
        raise DecisionAuditError(f"{field_name} '{tag}' uses noncanonical root alias '{parts[0]}'")


def _validate_compact_decision(decision: Any) -> None:
    if not isinstance(decision, Mapping):
        raise DecisionAuditError("resolution_decisions element must be a mapping")

    req_keys = {
        "group_key",
        "candidate_ids",
        "proposed_tags",
        "existing_alternatives",
        "model_checked",
        "outcome",
        "final_tag",
        "reason",
    }
    actual_keys = set(decision.keys())
    if not req_keys.issubset(actual_keys):
        missing = req_keys - actual_keys
        raise DecisionAuditError(f"decision record missing required keys: {missing}")
    if not actual_keys.issubset(req_keys):
        unexpected = actual_keys - req_keys
        raise DecisionAuditError(f"decision record has unexpected keys: {unexpected}")

    group_key = decision["group_key"]
    if not isinstance(group_key, str) or not _GROUP_KEY_RE.match(group_key):
        raise DecisionAuditError(f"group_key must be a 64-character lowercase hex string, got {group_key!r}")

    cand_ids = decision["candidate_ids"]
    if not isinstance(cand_ids, (list, tuple)) or len(cand_ids) == 0:
        raise DecisionAuditError("candidate_ids must be a non-empty list of strings")
    for cid in cand_ids:
        if not isinstance(cid, str) or len(cid) == 0:
            raise DecisionAuditError(f"candidate_id must be a non-empty string, got {cid!r}")
    if len(set(cand_ids)) != len(cand_ids):
        raise DecisionAuditError("candidate_ids contains duplicate entries within a decision record")

    prop_tags = decision["proposed_tags"]
    if not isinstance(prop_tags, (list, tuple)) or len(prop_tags) == 0:
        raise DecisionAuditError("proposed_tags must be a non-empty list of tag strings")
    for tag in prop_tags:
        _validate_tag_path(tag, "proposed_tags element")
    if len(set(prop_tags)) != len(prop_tags):
        raise DecisionAuditError("proposed_tags must be unique within a decision record")

    exist_alts = decision["existing_alternatives"]
    if not isinstance(exist_alts, (list, tuple)):
        raise DecisionAuditError("existing_alternatives must be a list of tag strings")
    for tag in exist_alts:
        _validate_tag_path(tag, "existing_alternatives element")
    if len(set(exist_alts)) != len(exist_alts):
        raise DecisionAuditError("existing_alternatives must be unique within a decision record")

    model_checked = decision["model_checked"]
    if not isinstance(model_checked, bool):
        raise DecisionAuditError(f"model_checked must be a boolean, got {type(model_checked)}")

    outcome = decision["outcome"]
    if not isinstance(outcome, str) or outcome not in ALLOWED_OUTCOMES:
        raise DecisionAuditError(f"outcome must be one of {ALLOWED_OUTCOMES}, got {outcome!r}")

    if outcome in {"reuse_existing", "retain_proposed"}:
        if not model_checked:
            raise DecisionAuditError(f"outcome {outcome} requires model_checked=True")
    else:
        if model_checked:
            raise DecisionAuditError(f"outcome {outcome} requires model_checked=False")

    final_tag = decision["final_tag"]
    _validate_tag_path(final_tag, "final_tag")

    if outcome == "reuse_existing":
        if final_tag not in exist_alts:
            raise DecisionAuditError(f"final_tag '{final_tag}' must be in existing_alternatives for reuse_existing")
    elif outcome in {
        "exact_proposed",
        "capacity_retained_proposed",
        "isolated_new",
        "retain_proposed",
    }:
        if final_tag not in prop_tags:
            raise DecisionAuditError(f"final_tag '{final_tag}' must be in proposed_tags for {outcome}")
    elif outcome == "exact_existing":
        if final_tag not in exist_alts and final_tag not in prop_tags:
            raise DecisionAuditError(f"final_tag '{final_tag}' must be in existing_alternatives or proposed_tags for exact_existing")

    reason = decision["reason"]
    if not isinstance(reason, str) or len(reason) == 0:
        raise DecisionAuditError(f"reason must be a non-empty string, got {reason!r}")


def _validate_audit_dict(
    audit: Mapping[str, Any],
    *,
    expected_pipeline_version: str = FOUR_PASS_PIPELINE_VERSION,
) -> None:
    if not isinstance(audit, Mapping):
        raise DecisionAuditError("audit must be a mapping")

    req_top_keys = {
        "schema_version",
        "pipeline_version",
        "benchmark",
        "case_id",
        "interaction_id",
        "note_prefix",
        "memory_worthy",
        "stage_status",
        "metrics",
    }
    actual_top_keys = set(audit.keys())
    if not req_top_keys.issubset(actual_top_keys):
        missing = req_top_keys - actual_top_keys
        raise DecisionAuditError(f"audit missing required top-level keys: {missing}")
    if not actual_top_keys.issubset(req_top_keys | {"source_exclusion"}):
        unexpected = actual_top_keys - req_top_keys - {"source_exclusion"}
        raise DecisionAuditError(f"audit has unexpected top-level keys: {unexpected}")

    if audit["schema_version"] != AUDIT_SCHEMA_VERSION:
        raise DecisionAuditError(
            f"schema_version must be {AUDIT_SCHEMA_VERSION!r}, got {audit['schema_version']!r}"
        )
    if audit["pipeline_version"] != expected_pipeline_version:
        raise DecisionAuditError(
            f"pipeline_version must be {expected_pipeline_version!r}, got {audit['pipeline_version']!r}"
        )

    for field_name in ("benchmark", "case_id", "interaction_id", "note_prefix"):
        val = audit[field_name]
        if not isinstance(val, str) or len(val) == 0:
            raise DecisionAuditError(f"{field_name} must be a non-empty string, got {val!r}")

    memory_worthy = audit["memory_worthy"]
    if not isinstance(memory_worthy, bool):
        raise DecisionAuditError(f"memory_worthy must be a boolean, got {type(memory_worthy)}")

    stage_status = audit["stage_status"]
    if not isinstance(stage_status, Mapping):
        raise DecisionAuditError("stage_status must be a mapping")
    req_stage_keys = set(ALLOWED_STAGE_KEYS)
    actual_stage_keys = set(stage_status.keys())
    if not req_stage_keys.issubset(actual_stage_keys):
        missing = req_stage_keys - actual_stage_keys
        raise DecisionAuditError(f"stage_status missing required keys: {missing}")
    if not actual_stage_keys.issubset(req_stage_keys):
        unexpected = actual_stage_keys - req_stage_keys
        raise DecisionAuditError(f"stage_status has unexpected keys: {unexpected}")

    for k, status_val in stage_status.items():
        if not isinstance(status_val, str) or status_val not in ALLOWED_STAGE_STATUSES:
            raise DecisionAuditError(
                f"stage_status['{k}'] must be one of {ALLOWED_STAGE_STATUSES}, got {status_val!r}"
            )

    metrics = audit["metrics"]
    if not isinstance(metrics, Mapping):
        raise DecisionAuditError("metrics must be a mapping")
    req_metrics_keys = {"mapping", "pruning"}
    actual_metrics_keys = set(metrics.keys())
    if not req_metrics_keys.issubset(actual_metrics_keys):
        missing = req_metrics_keys - actual_metrics_keys
        raise DecisionAuditError(f"metrics missing required keys: {missing}")
    if not actual_metrics_keys.issubset(req_metrics_keys):
        unexpected = actual_metrics_keys - req_metrics_keys
        raise DecisionAuditError(f"metrics has unexpected keys: {unexpected}")

    if "source_exclusion" in audit:
        try:
            validate_source_exclusion(audit["source_exclusion"])
        except ValueError as error:
            raise DecisionAuditError(str(error)) from error
        if (
            memory_worthy or any(value != "skip" for value in stage_status.values())
            or metrics != {"mapping": {}, "pruning": {}}
        ):
            raise DecisionAuditError("Excluded source must have empty metrics and skipped stages")

    # Validate mapping stage
    mapping_stage = metrics["mapping"]
    if not isinstance(mapping_stage, Mapping):
        raise DecisionAuditError("mapping metrics stage must be a mapping")
    if len(mapping_stage) > 0:
        req_mapping_keys = {
            "proposed",
            "retained",
            "discarded",
            "expected_candidates",
            "lost_candidates",
            "lost_candidate_ids",
        }
        opt_mapping_keys = {
            "canonical_root_rewrites",
            "recovered_reserved_preference_prefixes",
            "clock_separator_normalizations",
        }
        actual_mapping_keys = set(mapping_stage.keys())

        if not req_mapping_keys.issubset(actual_mapping_keys):
            missing = req_mapping_keys - actual_mapping_keys
            raise DecisionAuditError(f"mapping stage missing required keys: {missing}")
        if not actual_mapping_keys.issubset(req_mapping_keys | opt_mapping_keys):
            extra = actual_mapping_keys - (req_mapping_keys | opt_mapping_keys)
            raise DecisionAuditError(f"mapping stage has unexpected keys: {extra}")

        for k in req_mapping_keys - {"lost_candidate_ids"}:
            val = mapping_stage[k]
            if isinstance(val, bool) or not isinstance(val, int):
                raise DecisionAuditError(f"mapping {k} must be an integer, got {type(val)}")
            if val < 0:
                raise DecisionAuditError(f"mapping {k} must be non-negative, got {val}")

        for k in opt_mapping_keys & actual_mapping_keys:
            val = mapping_stage[k]
            if isinstance(val, bool) or not isinstance(val, int):
                raise DecisionAuditError(f"mapping {k} must be an integer, got {type(val)}")
            if val < 0:
                raise DecisionAuditError(f"mapping {k} must be non-negative, got {val}")

        lost_ids = mapping_stage["lost_candidate_ids"]
        if not isinstance(lost_ids, (list, tuple)):
            raise DecisionAuditError("mapping lost_candidate_ids must be a list or tuple")
        for elem in lost_ids:
            if not isinstance(elem, str):
                raise DecisionAuditError("lost_candidate_ids element must be a string")
            if len(elem) == 0:
                raise DecisionAuditError("lost_candidate_ids element must be non-empty")
        if len(set(lost_ids)) != len(lost_ids):
            raise DecisionAuditError("lost_candidate_ids elements must be unique")
        if len(lost_ids) != mapping_stage["lost_candidates"]:
            raise DecisionAuditError(
                f"lost_candidate_ids length ({len(lost_ids)}) must match lost_candidates ({mapping_stage['lost_candidates']})"
            )

        m_proposed = mapping_stage["proposed"]
        m_retained = mapping_stage["retained"]
        m_discarded = mapping_stage["discarded"]
        m_expected = mapping_stage["expected_candidates"]
        m_lost = mapping_stage["lost_candidates"]

        if m_proposed != m_retained + m_discarded:
            raise DecisionAuditError(
                f"mapping proposed ({m_proposed}) must equal retained ({m_retained}) + discarded ({m_discarded})"
            )
        if m_expected != m_proposed + m_lost:
            raise DecisionAuditError(
                f"mapping expected_candidates ({m_expected}) must equal proposed ({m_proposed}) + lost_candidates ({m_lost})"
            )

    # Validate pruning stage
    pruning_stage = metrics["pruning"]
    if not isinstance(pruning_stage, Mapping):
        raise DecisionAuditError("pruning metrics stage must be a mapping")
    if len(pruning_stage) > 0:
        req_pruning_keys = {
            "proposed",
            "retained",
            "discarded",
            "proposed_tags",
            "resolution_groups",
            "deterministic_groups",
            "model_resolved_groups",
            "final_tags",
            "merged",
            "reused_existing",
            "created_new",
            "resolution_decisions",
        }
        actual_pruning_keys = set(pruning_stage.keys())

        if not req_pruning_keys.issubset(actual_pruning_keys):
            missing = req_pruning_keys - actual_pruning_keys
            raise DecisionAuditError(f"pruning stage missing required keys: {missing}")
        if not actual_pruning_keys.issubset(req_pruning_keys):
            extra = actual_pruning_keys - req_pruning_keys
            raise DecisionAuditError(f"pruning stage has unexpected keys: {extra}")

        for k in req_pruning_keys - {"resolution_decisions"}:
            val = pruning_stage[k]
            if isinstance(val, bool) or not isinstance(val, int):
                raise DecisionAuditError(f"pruning {k} must be an integer, got {type(val)}")
            if val < 0:
                raise DecisionAuditError(f"pruning {k} must be non-negative, got {val}")

        decisions = pruning_stage["resolution_decisions"]
        if not isinstance(decisions, (list, tuple)):
            raise DecisionAuditError("pruning resolution_decisions must be a list or tuple")

        p_proposed = pruning_stage["proposed"]
        p_retained = pruning_stage["retained"]
        p_discarded = pruning_stage["discarded"]
        p_proposed_tags = pruning_stage["proposed_tags"]
        p_res_groups = pruning_stage["resolution_groups"]
        p_det_groups = pruning_stage["deterministic_groups"]
        p_mod_groups = pruning_stage["model_resolved_groups"]
        p_final_tags = pruning_stage["final_tags"]
        p_merged = pruning_stage["merged"]
        p_reused = pruning_stage["reused_existing"]
        p_created = pruning_stage["created_new"]

        if p_discarded != 0:
            raise DecisionAuditError(f"pruning discarded must be 0, got {p_discarded}")
        if p_retained != p_proposed:
            raise DecisionAuditError(f"pruning retained ({p_retained}) must equal proposed ({p_proposed})")
        if p_res_groups != p_det_groups + p_mod_groups:
            raise DecisionAuditError(
                f"pruning resolution_groups ({p_res_groups}) must equal deterministic_groups ({p_det_groups}) + model_resolved_groups ({p_mod_groups})"
            )
        if p_final_tags != p_reused + p_created:
            raise DecisionAuditError(
                f"pruning final_tags ({p_final_tags}) must equal reused_existing ({p_reused}) + created_new ({p_created})"
            )
        if p_merged != p_retained - p_final_tags:
            raise DecisionAuditError(
                f"pruning merged ({p_merged}) must equal retained ({p_retained}) - final_tags ({p_final_tags})"
            )
        if p_final_tags > p_retained:
            raise DecisionAuditError(
                f"pruning final_tags ({p_final_tags}) cannot exceed retained ({p_retained})"
            )
        if p_det_groups > p_res_groups:
            raise DecisionAuditError(
                f"pruning deterministic_groups ({p_det_groups}) cannot exceed resolution_groups ({p_res_groups})"
            )
        if p_mod_groups > p_res_groups:
            raise DecisionAuditError(
                f"pruning model_resolved_groups ({p_mod_groups}) cannot exceed resolution_groups ({p_res_groups})"
            )
        if p_reused > p_final_tags:
            raise DecisionAuditError(
                f"pruning reused_existing ({p_reused}) cannot exceed final_tags ({p_final_tags})"
            )
        if p_created > p_final_tags:
            raise DecisionAuditError(
                f"pruning created_new ({p_created}) cannot exceed final_tags ({p_final_tags})"
            )

        all_covered_cids = []
        distinct_group_keys = set()
        for dec in decisions:
            _validate_compact_decision(dec)
            all_covered_cids.extend(dec["candidate_ids"])
            distinct_group_keys.add(dec["group_key"])

        if len(set(all_covered_cids)) != len(all_covered_cids):
            raise DecisionAuditError("candidate_ids contains duplicate entries across resolution decisions")
        if len(all_covered_cids) != p_retained:
            raise DecisionAuditError(
                f"Total candidate coverage across decisions ({len(all_covered_cids)}) must equal retained ({p_retained})"
            )
        if len(distinct_group_keys) != p_res_groups:
            raise DecisionAuditError(
                f"Number of distinct decision group keys ({len(distinct_group_keys)}) must equal resolution_groups ({p_res_groups})"
            )


def _canonicalize_audit_dict(audit: Mapping[str, Any]) -> dict[str, Any]:
    raw_stage = audit.get("stage_status", {})
    canon_stage = {}
    if isinstance(raw_stage, Mapping):
        for k in ("user_concepts", "assistant_concepts", "mapping", "pruning"):
            if k in raw_stage:
                canon_stage[k] = raw_stage[k]
        for k, v in raw_stage.items():
            if k not in canon_stage:
                canon_stage[k] = v
    else:
        canon_stage = raw_stage

    raw_metrics = audit.get("metrics", {})
    canon_metrics = {}
    if isinstance(raw_metrics, Mapping):
        for k in ("mapping", "pruning"):
            if k in raw_metrics:
                if k == "pruning" and isinstance(raw_metrics[k], Mapping) and "resolution_decisions" in raw_metrics[k]:
                    p_stage = dict(raw_metrics[k])
                    raw_decs = p_stage.get("resolution_decisions", [])
                    if isinstance(raw_decs, (list, tuple)):
                        canon_decs = []
                        for dec in raw_decs:
                            if isinstance(dec, Mapping):
                                c_dec = {}
                                for dk in (
                                    "group_key",
                                    "candidate_ids",
                                    "proposed_tags",
                                    "existing_alternatives",
                                    "model_checked",
                                    "outcome",
                                    "final_tag",
                                    "reason",
                                ):
                                    if dk in dec:
                                        c_dec[dk] = dec[dk]
                                for dk, dv in dec.items():
                                    if dk not in c_dec:
                                        c_dec[dk] = dv
                                canon_decs.append(c_dec)
                            else:
                                canon_decs.append(dec)
                        p_stage["resolution_decisions"] = canon_decs
                    canon_metrics[k] = p_stage
                else:
                    canon_metrics[k] = copy.deepcopy(raw_metrics[k]) if isinstance(raw_metrics[k], Mapping) else raw_metrics[k]
        for k, v in raw_metrics.items():
            if k not in canon_metrics:
                canon_metrics[k] = v
    else:
        canon_metrics = raw_metrics

    canon_top = {}
    for k in (
        "schema_version",
        "pipeline_version",
        "benchmark",
        "case_id",
        "interaction_id",
        "note_prefix",
        "memory_worthy",
        "stage_status",
        "metrics",
    ):
        if k == "stage_status":
            canon_top[k] = canon_stage
        elif k == "metrics":
            canon_top[k] = canon_metrics
        elif k in audit:
            canon_top[k] = audit[k]
    for k, v in audit.items():
        if k not in canon_top:
            canon_top[k] = v
    return canon_top


def decision_audit_path(case_dir: Path, interaction_id: str) -> Path:
    """Return the canonical audit path for an interaction under case_dir."""
    if not isinstance(interaction_id, str) or len(interaction_id) == 0:
        raise DecisionAuditError("interaction_id must be a non-empty string")
    h = hashlib.sha256(interaction_id.encode("utf-8")).hexdigest()
    return case_dir / ".ingestion_audit" / f"{h}.json"


def build_decision_audit(
    *,
    benchmark: str,
    case_id: str,
    interaction_id: str,
    note_prefix: str,
    memory_worthy: bool,
    stage_status: Mapping[str, str],
    metrics: Mapping[str, object],
    source_exclusion: Mapping[str, object] | None = None,
) -> dict[str, object]:
    """Construct and strictly validate a fresh decision audit dictionary."""
    if not isinstance(benchmark, str) or len(benchmark) == 0:
        raise DecisionAuditError("benchmark must be a non-empty string")
    if not isinstance(case_id, str) or len(case_id) == 0:
        raise DecisionAuditError("case_id must be a non-empty string")
    if not isinstance(interaction_id, str) or len(interaction_id) == 0:
        raise DecisionAuditError("interaction_id must be a non-empty string")
    if not isinstance(note_prefix, str) or len(note_prefix) == 0:
        raise DecisionAuditError("note_prefix must be a non-empty string")
    if not isinstance(memory_worthy, bool):
        raise DecisionAuditError(f"memory_worthy must be a boolean, got {type(memory_worthy)}")

    clean_stage_status = copy.deepcopy(dict(stage_status)) if isinstance(stage_status, Mapping) else stage_status
    clean_metrics = copy.deepcopy(dict(metrics)) if isinstance(metrics, Mapping) else metrics

    audit: dict[str, Any] = {
        "schema_version": AUDIT_SCHEMA_VERSION,
        "pipeline_version": FOUR_PASS_PIPELINE_VERSION,
        "benchmark": benchmark,
        "case_id": case_id,
        "interaction_id": interaction_id,
        "note_prefix": note_prefix,
        "memory_worthy": memory_worthy,
        "stage_status": clean_stage_status,
        "metrics": clean_metrics,
    }
    if source_exclusion is not None:
        audit["source_exclusion"] = copy.deepcopy(dict(source_exclusion))

    _validate_audit_dict(audit)
    return _canonicalize_audit_dict(audit)


def load_source_exclusion_audit(case, interaction, case_dir: Path, prefix: str):
    """An audit alone completes a turn only for its exact excluded source."""
    exclusion = source_exclusion_for_turn(interaction)
    path = decision_audit_path(case_dir, interaction.turn_id)
    if exclusion is None or not path.is_file():
        return None
    audit = load_decision_audit(
        path, expected_benchmark=case.source, expected_case_id=case.case_id,
        expected_interaction_id=interaction.turn_id, expected_note_prefix=prefix,
    )
    if audit.get("source_exclusion") != exclusion:
        raise DecisionAuditError("Source exclusion audit differs from the current source")
    return audit


def write_decision_audit_atomic(
    case_dir: Path,
    audit: Mapping[str, object],
    *,
    allow_replace_uncommitted: bool = False,
    allow_repair_note_prefix: bool = False,
) -> Path:
    """Atomically persist a validated audit record to disk."""
    if not isinstance(audit, Mapping):
        raise DecisionAuditError("audit must be a mapping")
    _validate_audit_dict(audit)

    interaction_id = audit["interaction_id"]
    target_path = decision_audit_path(case_dir, interaction_id)
    audit_dir = target_path.parent

    canonical_bytes = json.dumps(
        audit,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8") + b"\n"

    if target_path.is_file():
        existing_bytes = target_path.read_bytes()
        if existing_bytes == canonical_bytes:
            return target_path

        if not allow_replace_uncommitted and not allow_repair_note_prefix:
            raise DecisionAuditError(
                f"Audit at {target_path} already exists with different content and allow_replace_uncommitted is False"
            )

        try:
            existing_audit = json.loads(existing_bytes.decode("utf-8"))
        except Exception as e:
            raise DecisionAuditError(f"Existing audit at {target_path} is malformed JSON: {e}") from e

        identity_keys = (
            "schema_version",
            "pipeline_version",
            "benchmark",
            "case_id",
            "interaction_id",
            "note_prefix",
        )
        for ik in identity_keys:
            if (
                ik == "note_prefix"
                and allow_repair_note_prefix
                and existing_audit.get(ik) != audit.get(ik)
            ):
                continue
            if existing_audit.get(ik) != audit.get(ik):
                raise DecisionAuditError(
                    f"Existing audit identity mismatch for '{ik}': existing={existing_audit.get(ik)!r} vs new={audit.get(ik)!r}"
                )
        if allow_repair_note_prefix:
            existing_with_repaired_prefix = dict(existing_audit)
            existing_with_repaired_prefix["note_prefix"] = audit["note_prefix"]
            if _canonicalize_audit_dict(existing_with_repaired_prefix) != _canonicalize_audit_dict(audit):
                raise DecisionAuditError(
                    "Note-prefix repair may not modify any other audit field"
                )

    audit_dir.mkdir(parents=True, exist_ok=True)

    temp_file: Path | None = None
    fd: int | None = None
    try:
        raw_fd, temp_path_str = tempfile.mkstemp(prefix=".tmp_audit_", suffix=".tmp", dir=str(audit_dir))
        temp_file = Path(temp_path_str)
        fd = raw_fd
        os.close(fd)
        fd = None

        with open(temp_file, "wb") as f:
            f.write(canonical_bytes)
            f.flush()
            os.fsync(f.fileno())

        os.replace(temp_file, target_path)
        temp_file = None

        try:
            dir_fd = os.open(str(audit_dir), os.O_RDONLY)
            try:
                os.fsync(dir_fd)
            finally:
                os.close(dir_fd)
        except OSError:
            pass

    except Exception:
        if fd is not None:
            try:
                os.close(fd)
            except OSError:
                pass
        if temp_file is not None and temp_file.exists():
            try:
                temp_file.unlink()
            except OSError:
                pass
        raise

    return target_path


def repair_note_prefix_mismatches_for_resume(
    cases: Iterable[Any],
    base_out_dir: Path,
) -> int:
    """Correct a sidecar prefix only when every other identity is verified.

    A note filename is the authoritative durable identity. This narrowly
    repairs legacy sidecars whose ``note_prefix`` disagrees with that filename,
    while leaving malformed or otherwise mismatched provenance fail-closed.
    """

    repaired = 0
    for case in cases:
        if not hasattr(case, "case_id"):
            continue
        case_dir = base_out_dir / case.artifact_name
        if not case_dir.exists():
            continue
        turn_ids = [str(interaction.turn_id) for interaction in case.turns]
        duplicate_turn_ids = sorted(
            turn_id
            for turn_id, count in Counter(turn_ids).items()
            if count > 1
        )
        if duplicate_turn_ids:
            raise DecisionAuditError(
                "Cannot repair note-prefix provenance for a case with duplicate "
                "interaction identities because the interactions share an audit "
                f"path: case_id={case.case_id!r}, duplicates={duplicate_turn_ids!r}"
            )
        note_paths_by_prefix = _note_paths_by_prefix(case_dir)
        for interaction in case.turns:
            if interaction.occurred_on is None or interaction.ordinal is None:
                continue
            note_prefix = (
                f"{interaction.occurred_on.isoformat()}-"
                f"{interaction.ordinal:03d}-"
            )
            matching_notes = note_paths_by_prefix.get(note_prefix, ())
            if len(matching_notes) != 1:
                continue
            path = decision_audit_path(case_dir, interaction.turn_id)
            if not path.is_file():
                continue
            try:
                audit = json.loads(path.read_text(encoding="utf-8"))
            except Exception as error:
                raise DecisionAuditError(
                    f"Failed to parse audit JSON at {path}: {error}"
                ) from error
            _validate_audit_dict(audit)
            for field, expected in (
                ("benchmark", case.source),
                ("case_id", case.case_id),
                ("interaction_id", interaction.turn_id),
            ):
                if audit.get(field) != expected:
                    raise DecisionAuditError(
                        f"{field} mismatch in {path}: expected {expected!r}, "
                        f"got {audit.get(field)!r}"
                    )
            if audit["note_prefix"] == note_prefix:
                continue
            repaired_audit = dict(audit)
            repaired_audit["note_prefix"] = note_prefix
            write_decision_audit_atomic(
                case_dir,
                repaired_audit,
                allow_repair_note_prefix=True,
            )
            repaired += 1
    return repaired


def load_decision_audit(
    path: Path,
    *,
    expected_benchmark: str,
    expected_case_id: str,
    expected_interaction_id: str,
    expected_note_prefix: str,
    expected_pipeline_version: str = FOUR_PASS_PIPELINE_VERSION,
) -> dict[str, object]:
    """Load and validate an audit file from disk, checking exact identity expectations."""
    if not isinstance(expected_benchmark, str) or len(expected_benchmark) == 0:
        raise DecisionAuditError("expected_benchmark must be a non-empty string")
    if not isinstance(expected_case_id, str) or len(expected_case_id) == 0:
        raise DecisionAuditError("expected_case_id must be a non-empty string")
    if not isinstance(expected_interaction_id, str) or len(expected_interaction_id) == 0:
        raise DecisionAuditError("expected_interaction_id must be a non-empty string")
    if not isinstance(expected_note_prefix, str) or len(expected_note_prefix) == 0:
        raise DecisionAuditError("expected_note_prefix must be a non-empty string")

    if not isinstance(path, Path):
        path = Path(path)

    if not path.is_file():
        raise DecisionAuditError(f"Audit file at {path} does not exist")

    try:
        raw_text = path.read_text(encoding="utf-8")
        audit_data = json.loads(raw_text)
    except Exception as e:
        raise DecisionAuditError(f"Failed to parse audit JSON at {path}: {e}") from e

    if not isinstance(audit_data, Mapping):
        raise DecisionAuditError("Loaded audit is not a JSON object")

    _validate_audit_dict(audit_data, expected_pipeline_version=expected_pipeline_version)

    if audit_data["benchmark"] != expected_benchmark:
        raise DecisionAuditError(
            f"Benchmark mismatch in {path}: expected '{expected_benchmark}', got '{audit_data['benchmark']}'"
        )
    if audit_data["case_id"] != expected_case_id:
        raise DecisionAuditError(
            f"Case ID mismatch in {path}: expected '{expected_case_id}', got '{audit_data['case_id']}'"
        )
    if audit_data["interaction_id"] != expected_interaction_id:
        raise DecisionAuditError(
            f"Interaction ID mismatch in {path}: expected '{expected_interaction_id}', got '{audit_data['interaction_id']}'"
        )
    if audit_data["note_prefix"] != expected_note_prefix:
        raise DecisionAuditError(
            f"Note prefix mismatch in {path}: expected '{expected_note_prefix}', got '{audit_data['note_prefix']}'"
        )

    return _canonicalize_audit_dict(audit_data)


def resume_case_issues(case: Any, case_dir: Path) -> tuple[str, ...]:
    """Return every condition that makes selective case resume unsafe.

    A reusable case must be empty, complete, or a contiguous prefix beginning
    at its first interaction. Every stored note must have its exact canonical
    decision audit. Explicitly excluded source records complete with an audit
    alone, checked against the current message snapshot. This prevents
    an earlier interaction from regenerating while later notes and ontology
    state from a different case history remain in place.
    """

    if not case_dir.exists():
        return ()

    expected: list[tuple[Any, str, Path]] = []
    turn_ids: list[str] = []
    prefixes: list[str] = []
    for interaction in case.turns:
        if interaction.occurred_on is None or interaction.ordinal is None:
            raise ValueError(
                f"TagGraph turn {interaction.turn_id!r} lacks note identity"
            )
        turn_id = str(interaction.turn_id)
        prefix = (
            f"{interaction.occurred_on.isoformat()}-"
            f"{interaction.ordinal:03d}-"
        )
        turn_ids.append(turn_id)
        prefixes.append(prefix)
        expected.append(
            (interaction, prefix, decision_audit_path(case_dir, turn_id))
        )

    duplicate_turn_ids = sorted(
        value for value, count in Counter(turn_ids).items() if count > 1
    )
    if duplicate_turn_ids:
        raise DecisionAuditError(
            "Cannot resume a case with duplicate interaction identities: "
            f"case_id={case.case_id!r}, duplicates={duplicate_turn_ids!r}"
        )
    duplicate_prefixes = sorted(
        value for value, count in Counter(prefixes).items() if count > 1
    )
    if duplicate_prefixes:
        raise DecisionAuditError(
            "Cannot resume a case with duplicate note prefixes: "
            f"case_id={case.case_id!r}, duplicates={duplicate_prefixes!r}"
        )

    issues: list[str] = []
    note_paths_by_prefix = _note_paths_by_prefix(case_dir)
    expected_prefixes = set(prefixes)
    for path in case_dir.glob("*.md"):
        if not path.is_file() or path.name == "ontology.md":
            continue
        match = _NOTE_FILENAME_PREFIX_RE.match(path.name)
        if match is None:
            issues.append(f"unrecognized_note:{path.name}")
        elif match.group(1) not in expected_prefixes:
            issues.append(f"unexpected_note_prefix:{match.group(1)}")

    expected_audit_paths = {audit_path for _, _, audit_path in expected}
    audit_dir = case_dir / ".ingestion_audit"
    if audit_dir.exists():
        for path in audit_dir.glob("*.json"):
            if path.is_file() and path not in expected_audit_paths:
                issues.append(f"unexpected_decision_audit:{path.name}")

    found_gap = False
    first_gap = None
    for index, (interaction, prefix, audit_path) in enumerate(expected, start=1):
        matching_notes = note_paths_by_prefix.get(prefix, ())
        if len(matching_notes) > 1:
            issues.append(f"multiple_notes:interaction={index}:prefix={prefix}")
        has_note = len(matching_notes) == 1
        has_audit = audit_path.is_file()
        excluded = source_exclusion_for_turn(interaction) is not None
        excluded_complete = False
        if excluded and matching_notes:
            issues.append(f"excluded_source_has_note:interaction={index}")
        if excluded and has_audit:
            try:
                excluded_complete = load_source_exclusion_audit(
                    case, interaction, case_dir, prefix
                ) is not None
            except Exception as error:
                issues.append(
                    f"invalid_source_exclusion_audit:interaction={index}:"
                    f"{type(error).__name__}:{error}"
                )
        has_output = has_note or excluded_complete

        if not has_output and first_gap is None:
            first_gap = index
            found_gap = True
        elif has_output and found_gap:
            issues.append(
                f"non_contiguous_note:interaction={index}:first_gap={first_gap}"
            )

        if has_note and not has_audit:
            issues.append(f"note_without_decision_audit:interaction={index}")
        elif has_audit and not has_note and not excluded_complete:
            issues.append(f"decision_audit_without_note:interaction={index}")
        elif has_note and has_audit:
            try:
                load_decision_audit(
                    audit_path,
                    expected_benchmark=case.source,
                    expected_case_id=case.case_id,
                    expected_interaction_id=interaction.turn_id,
                    expected_note_prefix=prefix,
                )
            except Exception as error:
                issues.append(
                    f"invalid_decision_audit:interaction={index}:"
                    f"{type(error).__name__}:{error}"
                )

    return tuple(issues)


def _next_case_reset_destination(base_out_dir: Path, artifact_name: str) -> Path:
    root = (
        base_out_dir
        / "_diagnostics"
        / "full_case_resets"
        / artifact_name
    )
    for sequence in range(1, 10000):
        candidate = root / f"reset-{sequence:04d}"
        if not candidate.exists():
            return candidate
    raise DecisionAuditError(
        f"Too many prior full-case reset archives under {root}"
    )


def quarantine_inconsistent_cases_for_resume(
    cases: Iterable[Any],
    base_out_dir: Path,
) -> tuple[dict[str, object], ...]:
    """Atomically quarantine every functional artifact for unsafe cases.

    Selectively removing one orphaned note can cause that interaction to
    regenerate beneath later notes and ontology state. Instead, move the whole
    case directory outside the active case namespace. The next run therefore
    starts that case at interaction one while the prior state remains
    recoverable under model-level diagnostics.
    """

    quarantined: list[dict[str, object]] = []
    for case in cases:
        if not hasattr(case, "case_id"):
            continue
        case_dir = base_out_dir / case.artifact_name
        issues = resume_case_issues(case, case_dir)
        if not issues:
            continue
        destination = _next_case_reset_destination(
            base_out_dir, str(case.artifact_name)
        )
        destination.parent.mkdir(parents=True, exist_ok=True)
        os.replace(case_dir, destination)
        record = {
            "benchmark": str(case.source),
            "case_id": str(case.case_id),
            "artifact_name": str(case.artifact_name),
            "issues": list(issues),
        }
        (destination / "full_case_reset.json").write_text(
            json.dumps(record, ensure_ascii=False, indent=2, sort_keys=True)
            + "\n",
            encoding="utf-8",
        )
        quarantined.append({**record, "destination": str(destination)})
    return tuple(quarantined)


def validate_sidecars_for_resume(
    cases: Iterable[Any],
    base_out_dir: Path,
) -> None:
    """Require empty, complete, or fully audited contiguous case prefixes."""
    for case in cases:
        if not hasattr(case, "case_id"):
            continue
        case_dir = base_out_dir / case.artifact_name
        issues = resume_case_issues(case, case_dir)
        if issues:
            preview = "; ".join(issues[:12])
            if len(issues) > 12:
                preview += f"; ... and {len(issues) - 12} more"
            raise DecisionAuditError(
                "Unsafe case resume state; refusing selective interaction "
                f"regeneration for case {case.case_id!r} at {case_dir}: {preview}"
            )
