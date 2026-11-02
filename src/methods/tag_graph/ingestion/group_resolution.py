"""Group resolution implementation for Pass 4 focused similarity-group resolution."""

from __future__ import annotations

import json
import re
import unicodedata
from dataclasses import dataclass
from typing import Mapping, Sequence

from src.methods.tag_graph.ingestion.canonical_reuse import (
    _is_valid_tag_syntax,
    canonicalize_tag_root,
)
from src.methods.tag_graph.ingestion.errors import (
    GroupResolutionCapacityError,
    GroupResolutionClosedSetConflictError,
    GroupResolutionError,
    GroupResolutionValidationError,
    StructuralResponseError,
)
from src.methods.tag_graph.ingestion.prompts import (
    format_group_resolution_prompt,
    format_group_resolution_repair_prompt,
)
from src.methods.tag_graph.ingestion.stage_runner import IngestionStageRunner
from src.methods.tag_graph.ingestion.validation import validate_final_tag_path
from src.methods.tag_graph.ingestion.tag_grouping import (
    GROUP_MAX_OUTPUT_TOKENS,
    GROUP_MAX_REASON_JSON_UTF8_BYTES,
    GROUP_MAX_RENDERED_PROMPT_UTF8_BYTES,
    GROUP_MAX_TOTAL_CONTEXT_TOKEN_UPPER_BOUND,
    GROUP_OUTPUT_TOKEN_FLOOR,
    GROUP_SEMANTIC_SCHEMA_VERSION,
    CAPACITY_RETAINED_PROPOSED,
    TagResolutionGroup,
    deterministic_retention_groups,
    verify_group_key,
)

GENERIC_RESOLUTION_REASON_DENYLIST = frozenset({
    "different",
    "more_specific",
    "new_concept",
    "no_equivalent",
    "not_equivalent",
    "none",
})

_REASON_TOKEN_RE = re.compile(r"[A-Za-z0-9]+")


def _has_same_tag_root(left: str, right: str) -> bool:
    """Return whether two validated tag paths stay in the same ontology root."""
    return left.partition("/")[0] == right.partition("/")[0]


@dataclass(frozen=True)
class GroupResolutionResult:
    mappings: list[dict[str, object]]
    metrics: dict[str, object]
    cached: bool


def validate_resolution_reason(
    reason: object,
    *,
    decision: str,
) -> str:
    """Validate explanation string for a resolution decision."""
    if type(reason) is not str:
        raise StructuralResponseError(f"Resolution reason must be exact str, got {type(reason)!r}")

    if reason != reason.strip():
        raise StructuralResponseError("Resolution reason must not contain leading or trailing whitespace")

    if any(unicodedata.category(ch) == "Cc" for ch in reason):
        raise StructuralResponseError("Resolution reason contains invalid control characters")

    encoded_json = json.dumps(reason, ensure_ascii=False).encode("utf-8")
    if len(encoded_json) > GROUP_MAX_REASON_JSON_UTF8_BYTES:
        raise StructuralResponseError(
            f"Resolution reason JSON size ({len(encoded_json)} bytes) exceeds limit ({GROUP_MAX_REASON_JSON_UTF8_BYTES} bytes)"
        )

    tokens = _REASON_TOKEN_RE.findall(reason)

    if decision == "reuse_existing":
        if len(reason) < 4:
            raise StructuralResponseError("reuse_existing reason must be at least 4 characters")
        if len(tokens) < 1:
            raise StructuralResponseError("reuse_existing reason must contain at least 1 alphanumeric token")
    elif decision == "retain_proposed":
        if len(reason) < 12:
            raise StructuralResponseError("retain_proposed reason must be at least 12 characters")
        if len(tokens) < 3:
            raise StructuralResponseError("retain_proposed reason must contain at least 3 alphanumeric tokens")
        norm_key = re.sub(r"[^A-Za-z0-9]+", "_", reason.lower()).strip("_")
        if norm_key in GENERIC_RESOLUTION_REASON_DENYLIST:
            raise StructuralResponseError(f"retain_proposed reason uses forbidden generic phrase: {reason!r}")
    else:
        raise StructuralResponseError(f"Unknown decision enum: {decision!r}")

    return reason


def validate_group_resolution_response(
    data: dict[str, object],
    *,
    group: TagResolutionGroup,
    proposed_mappings: Sequence[Mapping[str, object]],
) -> dict[str, object]:
    """Validate a parsed resolution response for an ambiguous group."""
    verify_group_key(group, proposed_mappings)

    if not isinstance(data, dict):
        raise StructuralResponseError("Response must be a dict")

    expected_ids = list(group.candidate_ids)
    expected_ids_set = set(expected_ids)
    candidate_positions = {c_id: i for i, c_id in enumerate(expected_ids)}

    if "closed_set_conflict" in data:
        if set(data.keys()) != {"resolutions", "closed_set_conflict"}:
            raise StructuralResponseError(
                "A closed-set conflict response must contain exactly "
                "'resolutions' and 'closed_set_conflict'"
            )
        if data.get("resolutions") != []:
            raise StructuralResponseError(
                "A closed-set conflict response must use an empty resolutions list"
            )
        conflict = data.get("closed_set_conflict")
        if not isinstance(conflict, dict) or set(conflict.keys()) != {
            "candidate_ids",
            "reason",
        }:
            raise StructuralResponseError(
                "closed_set_conflict must contain exactly candidate_ids and reason"
            )
        conflict_ids = conflict.get("candidate_ids")
        if conflict_ids != expected_ids:
            raise StructuralResponseError(
                "closed_set_conflict candidate_ids must list every group candidate "
                "exactly once in grounded order"
            )
        reason = conflict.get("reason")
        if (
            not isinstance(reason, str)
            or reason != reason.strip()
            or len(reason) < 20
            or len(_REASON_TOKEN_RE.findall(reason)) < 4
        ):
            raise StructuralResponseError(
                "closed_set_conflict reason must be a specific explanation with "
                "at least 20 characters and 4 tokens"
            )
        raise GroupResolutionClosedSetConflictError(
            "Pass 4 reported an irreconcilable closed set for group "
            f"{group.group_key}: {reason}",
            group_key=group.group_key,
            candidate_ids=expected_ids,
            reason=reason,
            allowed_existing_tags=sorted(
                alt.tag for alt in group.existing_alternatives
            ),
            allowed_proposed_tags=sorted(group.proposed_tags),
        )

    if set(data.keys()) != {"resolutions"}:
        raise StructuralResponseError("Response must contain exactly the top-level key 'resolutions'")

    resolutions = data.get("resolutions")
    if not isinstance(resolutions, list) or not resolutions:
        raise StructuralResponseError("'resolutions' must be a non-empty list")

    prop_map = {
        m["candidate_id"]: m
        for m in proposed_mappings
        if isinstance(m, Mapping) and "candidate_id" in m
    }

    group_existing_tags = {alt.tag for alt in group.existing_alternatives}
    group_proposed_tags = set(group.proposed_tags)
    closed_set_tags = group_existing_tags | group_proposed_tags

    seen_ids: set[str] = set()
    seen_final_tags: set[str] = set()
    normalized_resolutions: list[dict[str, object]] = []

    for item in resolutions:
        if not isinstance(item, dict):
            raise StructuralResponseError("Resolution item must be a dict")

        if set(item.keys()) != {"candidate_ids", "decision", "tag", "reason"}:
            raise StructuralResponseError("Resolution item keys must be exactly candidate_ids, decision, tag, reason")

        item_ids = item.get("candidate_ids")
        if not isinstance(item_ids, list) or not item_ids:
            raise StructuralResponseError("candidate_ids must be a non-empty list")

        for c_id in item_ids:
            if not isinstance(c_id, str) or c_id not in expected_ids_set:
                raise StructuralResponseError(f"Unknown or invalid candidate_id: {c_id!r}")
            if c_id in seen_ids:
                raise StructuralResponseError(f"Duplicate candidate_id in partition: {c_id!r}")
            seen_ids.add(c_id)

        # candidate_ids must be in grounded candidate order
        sorted_ids = sorted(item_ids, key=candidate_positions.__getitem__)
        if item_ids != sorted_ids:
            raise StructuralResponseError("candidate_ids inside resolution object must be in candidate order")

        decision = item.get("decision")
        if decision not in ("reuse_existing", "retain_proposed"):
            raise StructuralResponseError(f"Invalid decision enum: {decision!r}")

        tag = item.get("tag")
        if not isinstance(tag, str) or not tag or tag != tag.strip():
            raise StructuralResponseError(f"Invalid tag: {tag!r}")

        if not _is_valid_tag_syntax(tag):
            raise StructuralResponseError(f"Malformed tag syntax: {tag!r}")

        canon_tag, _ = canonicalize_tag_root(tag)
        if canon_tag != tag:
            raise StructuralResponseError(f"Tag {tag!r} must be canonicalized root form {canon_tag!r}")

        if decision == "reuse_existing":
            # The decision and partition are semantic model outputs, but an
            # exact path copy is only a closed-set serialization detail.  If
            # the chosen decision has exactly one legal path in the same
            # ontology root, preserve that decision and deterministically
            # repair an unsupported string.  Never cross roots or do this
            # when multiple paths remain because either would require
            # semantic inference.
            if tag not in closed_set_tags and len(group_existing_tags) == 1:
                sole_existing_tag = next(iter(group_existing_tags))
                if _has_same_tag_root(tag, sole_existing_tag):
                    tag = sole_existing_tag
            if tag not in group_existing_tags:
                raise GroupResolutionValidationError(
                    "unsupported_existing_path",
                    f"reuse_existing selected tag {tag!r} not in group existing alternatives {group_existing_tags!r}",
                    selected_tag=tag,
                    allowed_tags=sorted(group_existing_tags),
                    candidate_ids=list(item_ids),
                )
        elif decision == "retain_proposed":
            partition_proposed_tags = {
                prop_map[c_id]["tag"] for c_id in item_ids if c_id in prop_map
            }
            # Only repair a path that is outside the entire group closed set.
            # An existing path or a path supplied by another candidate must
            # remain a decision/provenance error rather than being silently
            # changed; a path from another ontology root must also remain
            # invalid.
            if (
                tag not in closed_set_tags
                and len(partition_proposed_tags) == 1
            ):
                sole_proposed_tag = next(iter(partition_proposed_tags))
                if _has_same_tag_root(tag, sole_proposed_tag):
                    tag = sole_proposed_tag
            if tag not in group_proposed_tags:
                raise GroupResolutionValidationError(
                    "unsupported_proposed_path",
                    f"retain_proposed selected tag {tag!r} not in group proposed tags {group_proposed_tags!r}",
                    selected_tag=tag,
                    allowed_tags=sorted(group_proposed_tags),
                    candidate_ids=list(item_ids),
                )
            # Provenance check: tag must originate from a candidate inside THIS partition
            if tag not in partition_proposed_tags:
                raise GroupResolutionValidationError(
                    "wrong_partition_provenance",
                    f"retain_proposed tag {tag!r} does not originate from any candidate inside its partition: {item_ids!r}",
                    selected_tag=tag,
                    allowed_tags=sorted(partition_proposed_tags),
                    candidate_ids=list(item_ids),
                )

        try:
            validate_final_tag_path(tag)
        except StructuralResponseError as error:
            raise GroupResolutionValidationError(
                "invalid_final_path", str(error), selected_tag=tag,
                candidate_ids=list(item_ids),
            ) from error
        if tag in seen_final_tags:
            raise GroupResolutionValidationError(
                "duplicate_final_path",
                f"Duplicate final tag in resolution response: {tag!r}",
                selected_tag=tag,
                candidate_ids=list(item_ids),
            )
        seen_final_tags.add(tag)

        reason = validate_resolution_reason(item.get("reason"), decision=decision)

        normalized_resolutions.append({
            "candidate_ids": sorted_ids,
            "decision": decision,
            "tag": tag,
            "reason": reason,
        })

    if seen_ids != expected_ids_set:
        raise GroupResolutionValidationError(
            "incomplete_partition",
            f"Resolution partition incomplete: got {seen_ids!r}, expected {expected_ids_set!r}",
            missing_candidate_ids=sorted(expected_ids_set - seen_ids),
            unexpected_candidate_ids=sorted(seen_ids - expected_ids_set),
        )

    # Order resolution objects by earliest candidate position
    normalized_resolutions.sort(key=lambda r: candidate_positions[r["candidate_ids"][0]])

    data.clear()
    data["resolutions"] = normalized_resolutions
    return data


def calculate_group_output_budget(
    *,
    group: TagResolutionGroup,
    proposed_mappings: Sequence[Mapping[str, object]],
) -> int:
    """Calculate the required output token budget for a TagResolutionGroup."""
    prop_map = {
        m["candidate_id"]: m
        for m in proposed_mappings
        if isinstance(m, Mapping) and "candidate_id" in m
    }
    candidate_tag_map = {
        cid: str(prop_map[cid]["tag"])
        for cid in group.candidate_ids
        if cid in prop_map and "tag" in prop_map[cid]
    }
    distinct_supplied_tags = set(group.proposed_tags) | {
        alt.tag for alt in group.existing_alternatives
    }
    max_partitions = min(
        len(group.candidate_ids),
        len(distinct_supplied_tags),
    )

    proposed_set = set(group.proposed_tags)

    path_info: list[tuple[int, str]] = []
    for tag in distinct_supplied_tags:
        enc_len = len(json.dumps(tag, ensure_ascii=False).encode("utf-8"))
        path_info.append((enc_len, tag))
    path_info.sort(key=lambda x: (-x[0], x[1]))

    selected_paths = [tag for _, tag in path_info[:max_partitions]]

    base_prefix = "capacity budget reason"
    x_count = 0
    while True:
        candidate_reason = base_prefix + "x" * x_count
        enc_bytes = len(json.dumps(candidate_reason, ensure_ascii=False).encode("utf-8"))
        if enc_bytes == GROUP_MAX_REASON_JSON_UTF8_BYTES:
            max_reason = candidate_reason
            break
        elif enc_bytes > GROUP_MAX_REASON_JSON_UTF8_BYTES:
            x_count -= 1
            max_reason = base_prefix + "x" * x_count
            break
        x_count += 1

    unused_candidates = list(group.candidate_ids)
    path_assignments: dict[str, list[str]] = {p: [] for p in selected_paths}

    # Step 4: For retain_proposed paths, reserve earliest unused candidate proposing that tag
    for path in selected_paths:
        if path in proposed_set:
            for cid in list(unused_candidates):
                if candidate_tag_map.get(cid) == path:
                    path_assignments[path].append(cid)
                    unused_candidates.remove(cid)
                    break

    # Step 5: For reuse_existing paths without assigned candidates, take earliest unused candidate
    for path in selected_paths:
        if path not in proposed_set and not path_assignments[path]:
            if unused_candidates:
                cid = unused_candidates.pop(0)
                path_assignments[path].append(cid)

    # Step 5b: Assign remaining unused candidates
    for cid in list(unused_candidates):
        prop_t = candidate_tag_map.get(cid)
        if prop_t in path_assignments and prop_t in proposed_set:
            path_assignments[prop_t].append(cid)
            unused_candidates.remove(cid)
        else:
            first_path = selected_paths[0]
            path_assignments[first_path].append(cid)
            unused_candidates.remove(cid)

    resolutions: list[dict[str, object]] = []
    candidate_positions = {c_id: i for i, c_id in enumerate(group.candidate_ids)}

    for path in selected_paths:
        assigned_cids = path_assignments[path]
        if not assigned_cids:
            continue
        assigned_cids.sort(key=candidate_positions.__getitem__)
        decision = "retain_proposed" if path in proposed_set else "reuse_existing"
        resolutions.append({
            "candidate_ids": assigned_cids,
            "decision": decision,
            "reason": max_reason,
            "tag": path,
        })

    resolutions.sort(key=lambda r: candidate_positions[r["candidate_ids"][0]])

    max_payload = {"resolutions": resolutions}

    dummy_mappings = [
        {
            "candidate_id": cid,
            "candidate_content": prop_map[cid]["candidate_content"] if cid in prop_map and "candidate_content" in prop_map[cid] else "dummy",
            "candidate_type": prop_map[cid]["candidate_type"] if cid in prop_map and "candidate_type" in prop_map[cid] else "fact",
            "category": prop_map[cid]["category"] if cid in prop_map and "category" in prop_map[cid] else "what",
            "tag": candidate_tag_map[cid],
        }
        for cid in group.candidate_ids
    ]
    validate_group_resolution_response(
        max_payload,
        group=group,
        proposed_mappings=dummy_mappings,
    )

    max_json = json.dumps(max_payload, ensure_ascii=False, separators=(",", ":"))
    raw_utf8_len = len(max_json.encode("utf-8"))

    return max(GROUP_OUTPUT_TOKEN_FLOOR, raw_utf8_len + 512)


def resolve_tag_groups(
    *,
    groups: Sequence[TagResolutionGroup],
    proposed_mappings: Sequence[Mapping[str, object]],
    current_tags: Sequence[str],
    stage_runner: IngestionStageRunner,
    model_context_limit: int,
    model_output_limit: int,
    context_log: str = "",
) -> GroupResolutionResult:
    """Synchronously resolve tag similarity groups via deterministic outcomes or focused LLM calls."""
    if type(model_context_limit) is not int or isinstance(model_context_limit, bool) or model_context_limit <= 0:
        raise GroupResolutionError(f"model_context_limit must be a positive int, got {model_context_limit!r}")

    if type(model_output_limit) is not int or isinstance(model_output_limit, bool) or model_output_limit <= 0:
        raise GroupResolutionError(f"model_output_limit must be a positive int, got {model_output_limit!r}")

    if not groups and not proposed_mappings:
        return GroupResolutionResult(mappings=[], metrics={}, cached=True)

    if not groups and proposed_mappings:
        raise GroupResolutionError("groups is empty but proposed_mappings is non-empty")

    if groups and not proposed_mappings:
        raise GroupResolutionError("groups is non-empty but proposed_mappings is empty")

    prop_candidate_ids = [
        m["candidate_id"]
        for m in proposed_mappings
        if isinstance(m, Mapping) and "candidate_id" in m
    ]
    if len(prop_candidate_ids) != len(proposed_mappings):
        raise GroupResolutionError("Invalid item in proposed_mappings: missing candidate_id")

    candidate_positions = {c_id: i for i, c_id in enumerate(prop_candidate_ids)}
    if len(candidate_positions) != len(prop_candidate_ids):
        raise GroupResolutionError("Duplicate candidate_id in proposed_mappings")

    group_candidate_ids: list[str] = []
    prev_first_pos = -1

    for g in groups:
        if not g.candidate_ids:
            raise GroupResolutionError("Group contains empty candidate_ids")

        # Candidate IDs inside each group must follow grounded candidate order
        prev_in_group_pos = -1
        for c_id in g.candidate_ids:
            if c_id not in candidate_positions:
                raise GroupResolutionError(f"Unknown candidate_id in group: {c_id!r}")
            pos = candidate_positions[c_id]
            if pos <= prev_in_group_pos:
                raise GroupResolutionError("Candidate IDs inside group must follow grounded candidate order")
            prev_in_group_pos = pos
            group_candidate_ids.append(c_id)

        first_pos = candidate_positions[g.candidate_ids[0]]
        if first_pos <= prev_first_pos:
            raise GroupResolutionError("Groups must be ordered by their earliest candidate position")
        prev_first_pos = first_pos

    if len(group_candidate_ids) != len(set(group_candidate_ids)):
        raise GroupResolutionError("Duplicate candidate_id across groups")

    if set(group_candidate_ids) != set(prop_candidate_ids) or len(group_candidate_ids) != len(prop_candidate_ids):
        raise GroupResolutionError(
            f"Group candidate IDs set {set(group_candidate_ids)!r} does not match proposed candidate IDs set {set(prop_candidate_ids)!r} exactly once"
        )

    effective_output_limit = min(GROUP_MAX_OUTPUT_TOKENS, model_output_limit)
    effective_context_limit = min(GROUP_MAX_TOTAL_CONTEXT_TOKEN_UPPER_BOUND, model_context_limit)

    prop_map = {
        m["candidate_id"]: m
        for m in proposed_mappings
        if isinstance(m, Mapping) and "candidate_id" in m
    }

    # 1. Preflight all ambiguous groups BEFORE any provider call. A group can
    # remain below the count limits yet exceed a request limit because of long
    # candidate text or a smaller configured model budget. Replace only those
    # capacity failures with lossless per-tag retention groups; never retry an
    # unchanged impossible request.
    resolved_groups: list[TagResolutionGroup] = []
    for group in groups:
        if group.deterministic_outcome is not None:
            resolved_groups.append(group)
            continue
        try:
            verify_group_key(group, proposed_mappings)
            prompt_text = format_group_resolution_prompt(
                group=group,
                proposed_mappings=proposed_mappings,
            )
            prompt_utf8_bytes = len(prompt_text.encode("utf-8"))
            if prompt_utf8_bytes > GROUP_MAX_RENDERED_PROMPT_UTF8_BYTES:
                raise GroupResolutionCapacityError(
                    "Group prompt UTF-8 byte length "
                    f"({prompt_utf8_bytes}) exceeds maximum allowed "
                    f"({GROUP_MAX_RENDERED_PROMPT_UTF8_BYTES})"
                )

            req_output_tokens = calculate_group_output_budget(
                group=group,
                proposed_mappings=proposed_mappings,
            )
            total_tokens = prompt_utf8_bytes + req_output_tokens
            if req_output_tokens > effective_output_limit:
                raise GroupResolutionCapacityError(
                    "Group required output tokens "
                    f"({req_output_tokens}) exceeds effective output limit "
                    f"({effective_output_limit})"
                )
            if total_tokens > effective_context_limit:
                raise GroupResolutionCapacityError(
                    "Group total context tokens "
                    f"({total_tokens}) exceeds effective context limit "
                    f"({effective_context_limit})"
                )
        except GroupResolutionCapacityError:
            resolved_groups.extend(
                deterministic_retention_groups(
                    candidate_ids=group.candidate_ids,
                    proposed_mappings=proposed_mappings,
                )
            )
        else:
            resolved_groups.append(group)

    groups = tuple(resolved_groups)
    ambiguous_groups = [g for g in groups if g.deterministic_outcome is None]
    preflight_budgets: dict[str, tuple[str, int]] = {}

    for g in ambiguous_groups:
        verify_group_key(g, proposed_mappings)
        prompt_text = format_group_resolution_prompt(
            group=g,
            proposed_mappings=proposed_mappings,
        )
        prompt_utf8_bytes = len(prompt_text.encode("utf-8"))

        req_output_tokens = calculate_group_output_budget(group=g, proposed_mappings=proposed_mappings)
        total_tokens = prompt_utf8_bytes + req_output_tokens

        preflight_budgets[g.group_key] = (prompt_text, req_output_tokens)

    # 2. Process groups in grounded candidate order
    all_resolution_objects: list[dict[str, object]] = []
    deterministic_count = 0
    model_resolved_count = 0
    cached_flags: list[bool] = []
    ambiguous_count = len(ambiguous_groups)
    ambiguous_idx = 0

    for g in groups:
        verify_group_key(g, proposed_mappings)
        existing_alts = sorted([alt.tag for alt in g.existing_alternatives])
        if g.deterministic_outcome:
            deterministic_count += 1
            outcome = g.deterministic_outcome

            if outcome in ("exact_existing", "reuse_existing"):
                target_tag = g.existing_alternatives[0].tag
                decision = "reuse_existing"
                reason = f"deterministic match with existing tag {target_tag}"
            elif outcome in {"exact_proposed", CAPACITY_RETAINED_PROPOSED}:
                target_tag = g.proposed_tags[0]
                decision = "retain_proposed"
                reason = (
                    f"capacity fallback retained proposed tag {target_tag}"
                    if outcome == CAPACITY_RETAINED_PROPOSED
                    else f"deterministic consensus proposed tag {target_tag}"
                )
            else:  # isolated_new
                target_tag = g.proposed_tags[0]
                decision = "retain_proposed"
                reason = "deterministic isolated proposed tag"

            seen_pt: set[str] = set()
            partition_proposed_tags: list[str] = []
            for cid in g.candidate_ids:
                if cid in prop_map:
                    pt = prop_map[cid].get("tag")
                    if pt and pt not in seen_pt:
                        seen_pt.add(pt)
                        partition_proposed_tags.append(pt)

            try:
                validate_final_tag_path(target_tag)
            except StructuralResponseError as error:
                raise GroupResolutionError(str(error)) from error
            all_resolution_objects.append({
                "candidate_ids": list(g.candidate_ids),
                "existing_alternatives": existing_alts,
                "final_tag": target_tag,
                "group_key": g.group_key,
                "model_checked": False,
                "outcome": outcome,
                "proposed_tags": partition_proposed_tags,
                "reason": reason,
            })
        else:
            ambiguous_idx += 1
            model_resolved_count += 1
            request_label = f"pass_4_group_resolution_g{ambiguous_idx}_of_{ambiguous_count}"
            prompt_text, req_output_tokens = preflight_budgets[g.group_key]

            def make_validator(target_group: TagResolutionGroup):
                def _val(raw_data: dict[str, object], soft: bool = False) -> dict[str, object]:
                    del soft
                    return validate_group_resolution_response(
                        raw_data,
                        group=target_group,
                        proposed_mappings=proposed_mappings,
                    )
                return _val

            def make_repair_prompt_builder(target_group: TagResolutionGroup):
                def _repair(base_prompt: str, error: Exception) -> str:
                    return format_group_resolution_repair_prompt(
                        base_prompt=base_prompt,
                        group=target_group,
                        error=error,
                        proposed_mappings=proposed_mappings,
                    )
                return _repair

            res = stage_runner.run(
                stage="pruning",
                cache_stage="pruning_group",
                request_label=request_label,
                prompt=prompt_text,
                validator=make_validator(g),
                expected_keys="resolutions",
                initial_temperature=0.0,
                validation_retry_temperature_step=0.0,
                max_tokens=req_output_tokens,
                use_cache=True,
                soft_final_validation=False,
                repair_prompt_builder=make_repair_prompt_builder(g),
            )

            cached_flags.append(res.cached)
            resolutions_data = res.parsed.get("resolutions", []) if isinstance(res.parsed, dict) else []
            for item in resolutions_data:
                c_ids = list(item["candidate_ids"])
                t_val = item["tag"]
                dec_val = item["decision"]
                reas_val = item.get("reason", "")

                seen_pt = set()
                partition_proposed_tags = []
                for cid in c_ids:
                    if cid in prop_map:
                        pt = prop_map[cid].get("tag")
                        if pt and pt not in seen_pt:
                            seen_pt.add(pt)
                            partition_proposed_tags.append(pt)

                all_resolution_objects.append({
                    "candidate_ids": c_ids,
                    "existing_alternatives": existing_alts,
                    "final_tag": t_val,
                    "group_key": g.group_key,
                    "model_checked": True,
                    "outcome": dec_val,
                    "proposed_tags": partition_proposed_tags,
                    "reason": reas_val,
                })

    # Clean & canonicalize turn-start current_tags for decision recomputation
    seen_current: set[str] = set()
    for t in current_tags:
        if not t or not isinstance(t, str) or t.startswith("preference/") or t.startswith("alias:"):
            continue
        if not _is_valid_tag_syntax(t):
            continue
        canon_t, _ = canonicalize_tag_root(t)
        if _is_valid_tag_syntax(canon_t):
            seen_current.add(canon_t)

    # 3. Regroup resolution objects that share identical final tag
    candidate_positions = {
        m["candidate_id"]: i for i, m in enumerate(proposed_mappings) if isinstance(m, Mapping)
    }
    all_resolution_objects.sort(
        key=lambda r: candidate_positions[r["candidate_ids"][0]]
    )

    final_tag_buckets: dict[str, list[dict[str, object]]] = {}
    final_tag_order: list[str] = []

    for r_obj in all_resolution_objects:
        tag = r_obj["final_tag"]
        if tag not in final_tag_buckets:
            final_tag_buckets[tag] = []
            final_tag_order.append(tag)
        final_tag_buckets[tag].append(r_obj)

    final_mappings: list[dict[str, object]] = []

    for tag in final_tag_order:
        r_objs = final_tag_buckets[tag]

        cat_ids_set: set[str] = set()
        for r in r_objs:
            cat_ids_set.update(r["candidate_ids"])

        merged_candidate_ids = sorted(cat_ids_set, key=candidate_positions.__getitem__)

        merged_categories: list[str] = []
        seen_cats: set[str] = set()
        for c_id in merged_candidate_ids:
            if c_id in prop_map:
                cat = prop_map[c_id].get("category")
                if cat and cat not in seen_cats:
                    seen_cats.add(cat)
                    merged_categories.append(cat)

        recomputed_decision = "reuse" if tag in seen_current else "new"

        final_mappings.append({
            "candidate_ids": merged_candidate_ids,
            "categories": merged_categories,
            "decision": recomputed_decision,
            "resolution_audit": tuple(r_objs),
            "tag": tag,
        })

    # Metrics
    proposed_cnt = len(proposed_mappings)
    retained_cnt = sum(len(m["candidate_ids"]) for m in final_mappings)
    discarded_cnt = proposed_cnt - retained_cnt  # 0
    proposed_tags_cnt = len({m["tag"] for m in proposed_mappings if isinstance(m, Mapping)})
    resolution_groups_cnt = len(groups)
    final_tags_cnt = len(final_mappings)
    merged_cnt = retained_cnt - final_tags_cnt
    reused_existing_cnt = sum(1 for m in final_mappings if m["decision"] == "reuse")
    created_new_cnt = sum(1 for m in final_mappings if m["decision"] == "new")

    metrics: dict[str, object] = {
        "created_new": created_new_cnt,
        "deterministic_groups": deterministic_count,
        "discarded": discarded_cnt,
        "final_tags": final_tags_cnt,
        "merged": merged_cnt,
        "model_resolved_groups": model_resolved_count,
        "proposed": proposed_cnt,
        "proposed_tags": proposed_tags_cnt,
        "resolution_decisions": tuple(all_resolution_objects),
        "resolution_groups": resolution_groups_cnt,
        "retained": retained_cnt,
        "reused_existing": reused_existing_cnt,
    }

    if ambiguous_count == 0:
        overall_cached = True
    else:
        overall_cached = all(cached_flags)

    return GroupResolutionResult(
        mappings=final_mappings,
        metrics=metrics,
        cached=overall_cached,
    )
