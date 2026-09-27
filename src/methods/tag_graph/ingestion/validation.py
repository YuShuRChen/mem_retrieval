import re
import json
import unicodedata
from typing import Union, List, Tuple, Callable, Sequence, Iterable
from src.methods.tag_graph.ingestion.errors import (
    MappingValidationError,
    StructuralResponseError,
)
from src.methods.tag_graph.canonical import normalize_tag
from src.methods.tag_graph.preference import PREFERENCE_TAG_ROOT, strip_preference_tag_prefix
from src.methods.tag_graph.ingestion.canonical_reuse import canonicalize_tag_root

ALLOWED_CATEGORIES = {"who", "what", "when", "where", "why", "extra"}
FORBIDDEN_EMPTY_TAGS = {"n/a", "none", "unknown", ""}
FORBIDDEN_TAG_COMPONENTS = {"n_a", "none", "unknown"}
_TAG_COMPONENT_RE = re.compile(r"^[a-z0-9][a-z0-9_.-]*$")
_CLOCK_COMPONENT_RE = re.compile(
    r"^(?P<hour>\d{1,2}):(?P<minute>\d{2})(?P<meridiem>_(?:am|pm))?$"
)

USER_CONCEPT_TYPES = frozenset({
    "entity", "topic", "fact", "constraint", "goal", "reason",
    "preference", "action", "event", "temporal", "location",
    "attribute",
})
ASSISTANT_CONCEPT_TYPES = frozenset({
    "entity", "topic", "fact", "constraint", "goal", "reason",
    "action", "event", "temporal", "location", "attribute",
    "recommendation", "solution_step", "explanation", "comparison",
    "conclusion", "reference", "claim",
})
ALL_CONCEPT_TYPES = USER_CONCEPT_TYPES | ASSISTANT_CONCEPT_TYPES


def _recover_reserved_preference_tag(tag: str) -> tuple[str, bool]:
    """Strip a model-invented preference/ prefix, rejecting ambiguous recovery.

    Only a safe rewrite is performed: the reserved preference/ prefix is
    stripped when the remainder is already a complete ORDINARY semantic path
    -- 2-6 components, and not itself starting with the reserved preference/
    prefix (e.g. a doubled "preference/preference/running" must not survive
    a single strip as "preference/running" and be accepted as safe). A
    remainder that is empty, too shallow, or still reserved is ambiguous --
    a candidate's type does not reliably identify the correct ontology
    parent -- so it is rejected as a structural failure instead of being
    paired with an invented parent. That lets Pass 3 catch the error
    immediately and ask the model for a corrected response, rather than
    silently caching a path that only fails later, at final-tag validation,
    or that still leaks a model-authored preference/ path past Pass 3.
    """

    base_tag, prefixed = strip_preference_tag_prefix(tag)
    if not prefixed:
        return tag, False

    parts = base_tag.split("/") if base_tag else []
    is_ordinary_semantic_path = (
        bool(base_tag)
        and 2 <= len(parts) <= 6
        and parts[0] != PREFERENCE_TAG_ROOT
    )
    if not is_ordinary_semantic_path:
        raise StructuralResponseError(
            f"used the reserved preference/ prefix. Return an ordinary "
            f"semantic path with 2-6 components. Do not return preference/... "
            f"or a one-component path. (tag: {tag!r})"
        )
    return base_tag, True


def _normalize_unambiguous_pass3_syntax(tag: str) -> tuple[str, bool]:
    """Normalize only syntax whose meaning is mechanically unambiguous.

    A colon is rewritten only when an entire path component is a valid clock
    value. Category prefixes and arbitrary colon-bearing text remain errors.
    """

    normalized = []
    changed = False
    for component in tag.split("/"):
        match = _CLOCK_COMPONENT_RE.fullmatch(component)
        if match is None:
            normalized.append(component)
            continue
        hour = int(match.group("hour"))
        minute = int(match.group("minute"))
        meridiem = match.group("meridiem")
        valid_hour = 1 <= hour <= 12 if meridiem else 0 <= hour <= 23
        if not valid_hour or not 0 <= minute <= 59:
            normalized.append(component)
            continue
        normalized.append(component.replace(":", "_", 1))
        changed = True
    return "/".join(normalized), changed


def _mapping_validation_error(
    *,
    code: str,
    candidate_id: str,
    candidate: dict,
    rejected_tag,
    message: str,
    **details,
) -> MappingValidationError:
    return MappingValidationError(
        code,
        f"Candidate {candidate_id} {message}",
        candidate_id=candidate_id,
        rejected_tag=rejected_tag,
        candidate_content=str(candidate.get("content", "")),
        candidate_type=str(candidate.get("type", "")),
        candidate_category=str(candidate.get("category", "")),
        **details,
    )


def _mapping_response_error(
    code: str,
    message: str,
    *,
    candidate_id: str | None = None,
    rejected_tag=None,
    **details,
) -> MappingValidationError:
    return MappingValidationError(
        code,
        message,
        candidate_id=candidate_id,
        rejected_tag=rejected_tag,
        **details,
    )


def _validate_ordinary_pass3_tag(
    tag: str,
    *,
    candidate_id: str,
    candidate: dict,
    rejected_tag,
) -> None:
    """Enforce the complete Pass 3 tag-shape contract on every normalized tag.

    Every tag Pass 3 emits -- recovered from a preference/ prefix or not --
    must pass the general structural rules in validate_tag_path AND already
    be an ordinary 2-6 component semantic path that never itself begins with
    the reserved preference/ prefix. Combining both checks in one helper,
    called unconditionally for every candidate in both the live and cached
    branches, keeps the complete contract in one place so a future call site
    cannot apply only part of it (e.g. a doubled "preference/preference/x"
    surviving a single strip as "preference/x" must still be rejected here).
    """
    error_kwargs = {
        "candidate_id": candidate_id,
        "candidate": candidate,
        "rejected_tag": rejected_tag,
    }
    if not tag:
        raise _mapping_validation_error(
            code="empty_tag", message="returned an empty tag", **error_kwargs
        )
    if tag.lower() in FORBIDDEN_EMPTY_TAGS:
        raise _mapping_validation_error(
            code="empty_placeholder_tag",
            message=f"returned an empty placeholder tag: {tag!r}",
            **error_kwargs,
        )
    if tag.startswith("/") or tag.endswith("/"):
        raise _mapping_validation_error(
            code="invalid_path_boundary",
            message=f"returned a path that starts or ends with '/': {tag!r}",
            **error_kwargs,
        )
    if "//" in tag:
        raise _mapping_validation_error(
            code="empty_path_component",
            message=f"returned an empty path component: {tag!r}",
            **error_kwargs,
        )
    if tag.startswith("#") or re.match(r"^[a-z]+:", tag):
        raise _mapping_validation_error(
            code="illegal_category_prefix",
            message=f"returned a category-prefixed tag: {tag!r}",
            **error_kwargs,
        )
    parts = tag.split("/")
    if len(parts) < 2:
        raise _mapping_validation_error(
            code="path_too_shallow",
            message=f"returned {len(parts)} path component; 2-6 are required: {tag!r}",
            component_count=len(parts),
            **error_kwargs,
        )
    if len(parts) > 6:
        raise _mapping_validation_error(
            code="path_too_deep",
            message=f"returned {len(parts)} path components; 2-6 are required: {tag!r}",
            component_count=len(parts),
            **error_kwargs,
        )
    if parts[0] == PREFERENCE_TAG_ROOT:
        raise _mapping_validation_error(
            code="reserved_preference_prefix",
            message=f"used the reserved preference/ prefix: {tag!r}",
            **error_kwargs,
        )
    if any(part in FORBIDDEN_TAG_COMPONENTS for part in parts) or (
        len(parts) >= 2 and parts[-2:] == ["n", "a"]
    ):
        raise _mapping_validation_error(
            code="reserved_placeholder_component",
            message=f"used a reserved empty placeholder component: {tag!r}",
            **error_kwargs,
        )
    if any("{" in part or "}" in part for part in parts):
        raise _mapping_validation_error(
            code="placeholder_syntax",
            message=f"returned brace placeholder syntax instead of a literal path: {tag!r}",
            **error_kwargs,
        )
    for part in parts:
        if not _TAG_COMPONENT_RE.fullmatch(part):
            raise _mapping_validation_error(
                code="invalid_component_syntax",
                message=f"returned invalid tag path syntax: {tag!r}",
                invalid_component=part,
                **error_kwargs,
            )
        if part.endswith(".") or ".." in part:
            raise _mapping_validation_error(
                code="invalid_period_placement",
                message=f"returned invalid period placement: {tag!r}",
                invalid_component=part,
                **error_kwargs,
            )

    # Defensive lockstep check with the shared persisted-tag contract.
    validate_tag_path(tag)



_CONCEPT_TYPE_ALIASES = {
    "entities": "entity",
    "topics": "topic",
    "facts": "fact",
    "constraints": "constraint",
    "goals": "goal",
    "reasons": "reason",
    "preferences": "preference",
    "actions": "action",
    "events": "event",
    "time": "temporal",
    "times": "temporal",
    "locations": "location",
    "attributes": "attribute",
    "recommendations": "recommendation",
    "solution_steps": "solution_step",
    "explanations": "explanation",
    "comparisons": "comparison",
    "conclusions": "conclusion",
    "references": "reference",
    "claims": "claim",
    "self_claim": "claim",
    "assistant_claim": "claim",
}


def normalize_match_segment(text: str) -> str:
    """Normalize formatting while preserving token order."""
    text = unicodedata.normalize("NFKC", text).casefold()

    text = text.replace("\u201c", '"').replace("\u201d", '"')
    text = text.replace("\u2018", "'").replace("\u2019", "'")
    text = text.replace("\u2013", "-").replace("\u2014", "-")
    text = text.replace("\u00d7", "*")

    # Preserve visible text from Markdown links.
    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)

    # Remove common Markdown formatting markers.
    text = re.sub(r"[`*_~]", "", text)

    # Match words rather than punctuation and formatting.
    text = re.sub(r"[^\w]+", " ", text, flags=re.UNICODE)
    return re.sub(r"\s+", " ", text).strip()


def check_evidence_in_source(evidence: str, source_text: str) -> bool:
    """Compatibility wrapper around the designated-source evidence matcher."""
    from src.methods.tag_graph.ingestion.evidence import match_evidence

    return match_evidence(
        evidence,
        current_source=source_text,
    ).grounded


def remove_format_characters(text: str) -> str:
    if not text:
        return ""
    return "".join(
        ch for ch in text
        if unicodedata.category(ch) != "Cf"
    )



def coerce_tag_list(value) -> list[str]:
    if value is None:
        return []

    if isinstance(value, list):
        ret = []
        for x in value:
            if isinstance(x, str):
                ret.append(x)
            elif isinstance(x, (int, float, bool)):
                ret.append(str(x))
            else:
                raise StructuralResponseError(
                    "Pruning category list elements must be strings or scalars"
                )
        return ret

    if isinstance(value, str):
        stripped = value.strip()

        if stripped.startswith("[") and stripped.endswith("]"):
            try:
                parsed = json.loads(stripped)
                if isinstance(parsed, list):
                    return coerce_tag_list(parsed)
            except json.JSONDecodeError:
                pass

        return [value]

    if isinstance(value, (int, float, bool)):
        return [str(value)]

    raise StructuralResponseError(
        "Pruning category must be a string, list, or null"
    )


def normalize_pruned_response_dict(data: dict) -> None:
    """Normalize top-level keys in Pass 4 JSON response in-place."""
    if not isinstance(data, dict):
        return

    normalized = {
        category: []
        for category in ALLOWED_CATEGORIES
    }

    # Extract _metrics if present to preserve it
    metrics = data.pop("_metrics", None)

    for raw_key, value in list(data.items()):
        category = normalize_category_strict(raw_key)
        if category is None:
            raise StructuralResponseError(
                f"Pass 4 response dict contains invalid category key: {raw_key!r}"
            )
        normalized[category].extend(
            coerce_tag_list(value)
        )

    data.clear()
    data.update(normalized)
    if metrics is not None:
        data["_metrics"] = metrics


def validate_tag_path(tag: str) -> None:
    if not isinstance(tag, str):
        raise StructuralResponseError("Tag must be a string")

    if not tag:
        raise StructuralResponseError("Tag cannot be empty")

    if tag != tag.strip():
        raise StructuralResponseError("Tag path cannot contain leading or trailing whitespace")

    if tag.lower() in FORBIDDEN_EMPTY_TAGS:
        raise StructuralResponseError(f"Tag cannot be an empty placeholder: {tag}")

    if tag.startswith("/") or tag.endswith("/"):
        raise StructuralResponseError(f"Tag cannot start or end with '/': {tag}")

    if "//" in tag:
        raise StructuralResponseError(f"Tag contains an empty path component: {tag}")

    if tag.startswith("#") or ":" in tag:
        raise StructuralResponseError(f"Tag contains a category prefix: {tag}")

    parts = tag.split("/")

    if not 1 <= len(parts) <= 6:
        raise StructuralResponseError(f"Tag must have depth 1-6: {tag}")

    if any(part in FORBIDDEN_TAG_COMPONENTS for part in parts) or (
        len(parts) >= 2 and parts[-2:] == ["n", "a"]
    ):
        raise StructuralResponseError(
            f"Tag contains an empty placeholder component: {tag}"
        )

    for part in parts:
        if not _TAG_COMPONENT_RE.fullmatch(part):
            raise StructuralResponseError(f"Invalid tag path syntax: {tag}")

        if part.endswith(".") or ".." in part:
            raise StructuralResponseError(f"Invalid period placement in tag: {tag}")


def validate_final_tag_path(tag: str) -> None:
    """Validate a persisted tag, including Python-derived preference indexes."""

    base_tag, is_preference_index = strip_preference_tag_prefix(tag)
    if is_preference_index and not base_tag:
        raise StructuralResponseError("Preference index requires a semantic base tag")
    target = base_tag if is_preference_index else tag
    validate_tag_path(target)
    parts = target.split("/")
    if len(parts) < 2:
        raise StructuralResponseError(f"Final tag path must have 2-6 components, got broad parent: {tag}")


def coerce_text_field(value, *, allow_scalar=True):
    if isinstance(value, str):
        return value.strip()

    if allow_scalar and isinstance(value, (int, float, bool)):
        return str(value)

    if (
        isinstance(value, list)
        and len(value) == 1
        and isinstance(value[0], str)
    ):
        return value[0].strip()

    return None


def normalize_concept_type_strict(
    value,
    *,
    allowed_types=None,
) -> str | None:
    """Strictly normalize a concept type, returning None if unsupported."""
    raw_type = coerce_text_field(value, allow_scalar=False)
    if not raw_type:
        return None

    normalized = re.sub(
        r"_+",
        "_",
        re.sub(r"[^a-z0-9]+", "_", raw_type.strip().lower()),
    ).strip("_")
    normalized = _CONCEPT_TYPE_ALIASES.get(normalized, normalized)

    allowed = ALL_CONCEPT_TYPES if allowed_types is None else allowed_types
    if normalized in allowed:
        return normalized
    return None


def normalize_category_strict(
    value,
) -> str | None:
    """Strictly normalize a category name, returning None if unsupported."""
    if not isinstance(value, str):
        return None
    cat_clean = value.strip().lower()
    if cat_clean in ALLOWED_CATEGORIES:
        return cat_clean
    return None


def normalize_concept_entry(
    concept,
    *,
    allowed_types=None,
) -> dict | None:
    """Repair the deterministic shape of one extracted concept, if possible."""

    if not isinstance(concept, dict):
        return None

    concept_type = normalize_concept_type_strict(
        concept.get("type"),
        allowed_types=allowed_types,
    )
    category = normalize_category_strict(concept.get("category"))
    content = coerce_text_field(concept.get("content"))
    evidence = coerce_text_field(concept.get("evidence"))
    if not concept_type or not category or not content or not evidence:
        return None

    return {
        "type": concept_type,
        "category": category,
        "content": content,
        "evidence": evidence,
    }


def concept_identity(concept: dict) -> tuple[str, str, str]:
    """Return an order-preserving exact-deduplication identity."""

    def normalized_field(value) -> str:
        return re.sub(r"\s+", " ", str(value).strip()).casefold()

    return (
        normalized_field(concept.get("type", "")),
        normalized_field(concept.get("content", "")),
        normalized_field(concept.get("evidence", "")),
    )


def transliterate_tag(tag: str) -> str:
    if not isinstance(tag, str):
        return tag

    tag = tag.strip().lower()

    # Remove Latin diacritics while preserving the remaining characters.
    tag = unicodedata.normalize("NFKD", tag)
    tag = tag.encode("ascii", "ignore").decode("ascii")

    # Preserve path structure, including malformed empty components,
    # so validation can detect and reject them.
    segments = [
        re.sub(r"\s+", "_", segment.strip())
        for segment in tag.split("/")
    ]

    return "/".join(segments)


def _normalize_pass3_mapping_tag(
    original_tag: str,
    *,
    candidate_id: str,
    candidate: dict,
) -> tuple[str, bool, bool, bool]:
    """Normalize one Pass-3 tag and return its auditable rewrite flags."""

    transliterated = transliterate_tag(original_tag)
    syntax_normalized, clock_separator_normalized = (
        _normalize_unambiguous_pass3_syntax(transliterated)
    )
    try:
        ordinary_tag, recovered = _recover_reserved_preference_tag(
            syntax_normalized
        )
    except StructuralResponseError as error:
        raise _mapping_validation_error(
            code="reserved_preference_prefix",
            candidate_id=candidate_id,
            candidate=candidate,
            rejected_tag=original_tag,
            message=str(error),
        ) from error
    canonical_tag, root_rewritten = canonicalize_tag_root(ordinary_tag)
    _validate_ordinary_pass3_tag(
        canonical_tag,
        candidate_id=candidate_id,
        candidate=candidate,
        rejected_tag=original_tag,
    )
    return (
        canonical_tag,
        bool(recovered),
        bool(root_rewritten),
        bool(clock_separator_normalized),
    )


def validate_concept_response_generator(
    source_text: str,
    history_context: str,
    context_log: str = "",
    log_fn: Callable[[str], None] = print,
    max_concepts: int | None = None,
    allowed_types=None,
):
    def validator(data: dict, soft: bool = False) -> None:
        del soft
        # Compatibility entry point. Production Pass 1/2 calls the complete
        # recovery orchestrator; this wrapper delegates candidate decisions to
        # the same contracts instead of maintaining a second validation policy.
        from src.methods.tag_graph.ingestion.extraction import (
            assess_response,
            deduplicate_validated,
            normalize_concepts_container,
        )

        concepts = normalize_concepts_container(data)
        assessment = assess_response(
            concepts,
            attempt=1,
            current_source=source_text,
            previous_context=history_context,
            allowed_types=allowed_types,
        )
        prefix = f"[{context_log}] " if context_log else ""
        for candidate in assessment.candidates:
            if candidate.disposition.value in {
                "llm_repairable",
                "hard_invalid",
            }:
                log_fn(
                    f"  {prefix}[CONCEPT REJECTED] "
                    f"{candidate.temporary_id}: {candidate.reason}"
                )
        if assessment.needs_full_retry:
            raise StructuralResponseError(
                "Concept response requires a complete extraction retry"
            )

        winners = deduplicate_validated(assessment.valid)
        valid_concepts = []
        for item in winners:
            if item.type_issue is not None or item.category_issue is not None:
                raise StructuralResponseError(
                    "Concept response contains candidate with unresolved classification"
                )
            valid_concepts.append(dict(item.candidate))


        if max_concepts is not None and len(valid_concepts) > max_concepts:

            log_fn(
                f"  {prefix}[CONCEPT LIMIT] Retaining first "
                f"{max_concepts} of {len(valid_concepts)} grounded concepts."
            )
            valid_concepts = valid_concepts[:max_concepts]
        data["concepts"] = valid_concepts

    return validator


def validate_mapping_response_generator(candidates: list):
    def validator(data: dict, soft: bool = False) -> None:
        del soft
        if not isinstance(data, dict):
            raise _mapping_response_error(
                "invalid_response_shape",
                "Mapping response must be an object",
            )

        raw_val = data.get("mappings")
        if isinstance(raw_val, str):
            try:
                parsed_val = json.loads(raw_val)
                if isinstance(parsed_val, (dict, list)):
                    raw_val = parsed_val
            except json.JSONDecodeError as error:
                raise _mapping_response_error(
                    "invalid_mappings_json",
                    "Mapping response is not valid JSON",
                ) from error

        if isinstance(raw_val, dict):
            raw_mappings = [raw_val]
        elif isinstance(raw_val, list):
            raw_mappings = raw_val
        else:
            raise _mapping_response_error(
                "missing_mappings_list",
                "Mapping response requires a mappings list",
            )

        candidate_by_id = {
            str(candidate["id"]): candidate
            for candidate in candidates
        }
        expected_ids = set(candidate_by_id)

        has_norm_key_count = sum(
            1 for m in raw_mappings
            if isinstance(m, dict) and "normalization" in m
        )

        if has_norm_key_count > 0:
            if has_norm_key_count != len(raw_mappings):
                raise StructuralResponseError(
                    "Inconsistent normalization provenance: mixed cached and live entries"
                )
            for m in raw_mappings:
                norm = m.get("normalization")
                if not isinstance(norm, dict):
                    raise StructuralResponseError(
                        "Mapping entry normalization record must be a dictionary"
                    )
            is_cached = True
        else:
            is_cached = False

        if not is_cached and "_metrics" in data:
            raise _mapping_response_error(
                "unexpected_normalization_metrics",
                "Cached mapping missing normalization provenance record",
            )

        mappings_by_candidate_id = {}

        for mapping_entry in raw_mappings:
            if not isinstance(mapping_entry, dict):
                raise _mapping_response_error(
                    "mapping_entry_not_object",
                    "Mapping entry must be a dictionary",
                )

            c_id = str(mapping_entry.get("candidate_id", "")).strip()
            if c_id not in expected_ids:
                raise _mapping_response_error(
                    "unknown_candidate_id",
                    f"Unknown candidate ID: {c_id!r}",
                    candidate_id=c_id or None,
                )
            if c_id in mappings_by_candidate_id:
                raise _mapping_response_error(
                    "duplicate_candidate_id",
                    f"Duplicate candidate ID: {c_id!r}",
                    candidate_id=c_id,
                )

            cand = candidate_by_id[c_id]
            category = normalize_category_strict(cand.get("category"))
            if category is None:
                raise StructuralResponseError(
                    "Pass 3 received candidate with invalid category"
                )

            norm = mapping_entry.get("normalization")

            if is_cached:
                original_tag = norm.get("original_tag")
                if not isinstance(original_tag, str):
                    raise StructuralResponseError("original_tag must be a string")

                stored_recovered = norm.get("reserved_preference_prefix_recovered")
                if not isinstance(stored_recovered, bool):
                    raise StructuralResponseError(
                        "reserved_preference_prefix_recovered must be a boolean"
                    )

                stored_rewritten = norm.get("canonical_root_rewritten")
                if not isinstance(stored_rewritten, bool):
                    raise StructuralResponseError(
                        "canonical_root_rewritten must be a boolean"
                    )

                stored_clock_normalized = norm.get(
                    "clock_separator_normalized", False
                )
                if not isinstance(stored_clock_normalized, bool):
                    raise StructuralResponseError(
                        "clock_separator_normalized must be a boolean"
                    )

                (
                    canon_tag,
                    recovered,
                    root_rewritten,
                    clock_separator_normalized,
                ) = _normalize_pass3_mapping_tag(
                    original_tag,
                    candidate_id=c_id,
                    candidate=cand,
                )

                stored_tag = mapping_entry.get("tag")
                if stored_tag != canon_tag:
                    raise StructuralResponseError(
                        f"Cached tag {stored_tag!r} does not match recomputed tag {canon_tag!r}"
                    )
                if stored_recovered != bool(recovered):
                    raise StructuralResponseError(
                        "Inconsistent reserved preference prefix recovery flag"
                    )
                if stored_rewritten != bool(root_rewritten):
                    raise StructuralResponseError(
                        "Inconsistent canonical root rewrite flag"
                    )
                if stored_clock_normalized != bool(clock_separator_normalized):
                    raise StructuralResponseError(
                        "Inconsistent clock separator normalization flag"
                    )

                norm_record = {
                    "original_tag": original_tag,
                    "reserved_preference_prefix_recovered": bool(recovered),
                    "canonical_root_rewritten": bool(root_rewritten),
                    "clock_separator_normalized": bool(
                        clock_separator_normalized
                    ),
                }

                out_entry = {
                    "candidate_id": c_id,
                    "category": category,
                    "tag": canon_tag,
                    "normalization": norm_record,
                }
            else:
                raw_tag = mapping_entry.get("tag")
                if not isinstance(raw_tag, str):
                    raise _mapping_validation_error(
                        code="tag_not_string",
                        candidate_id=c_id,
                        candidate=cand,
                        rejected_tag=raw_tag,
                        message="returned a tag that is not a string",
                    )

                original_tag = raw_tag
                (
                    canon_tag,
                    recovered,
                    root_rewritten,
                    clock_separator_normalized,
                ) = _normalize_pass3_mapping_tag(
                    original_tag,
                    candidate_id=c_id,
                    candidate=cand,
                )

                norm_record = {
                    "original_tag": original_tag,
                    "reserved_preference_prefix_recovered": bool(recovered),
                    "canonical_root_rewritten": bool(root_rewritten),
                    "clock_separator_normalized": bool(
                        clock_separator_normalized
                    ),
                }

                out_entry = {
                    "candidate_id": c_id,
                    "category": category,
                    "tag": canon_tag,
                    "normalization": norm_record,
                }

            mappings_by_candidate_id[c_id] = out_entry

        if set(mappings_by_candidate_id.keys()) != expected_ids or len(mappings_by_candidate_id) != len(expected_ids):
            missing_ids = sorted(expected_ids - set(mappings_by_candidate_id))
            raise _mapping_response_error(
                "incomplete_candidate_coverage",
                "Mapping response does not cover all candidates exactly once",
                missing_candidate_ids=missing_ids,
            )

        normalized_mappings = [
            mappings_by_candidate_id[str(candidate["id"])]
            for candidate in candidates
        ]

        recovered_reserved_prefixes = sum(
            1 for m in normalized_mappings if m["normalization"]["reserved_preference_prefix_recovered"]
        )
        canonical_root_rewrites = sum(
            1 for m in normalized_mappings if m["normalization"]["canonical_root_rewritten"]
        )
        clock_separator_normalizations = sum(
            1
            for m in normalized_mappings
            if m["normalization"]["clock_separator_normalized"]
        )

        metrics = {
            "proposed": len(normalized_mappings),
            "retained": len(normalized_mappings),
            "discarded": 0,
            "expected_candidates": len(expected_ids),
            "lost_candidates": 0,
            "lost_candidate_ids": [],
        }
        if recovered_reserved_prefixes:
            metrics["recovered_reserved_preference_prefixes"] = recovered_reserved_prefixes
        if canonical_root_rewrites:
            metrics["canonical_root_rewrites"] = canonical_root_rewrites
        if clock_separator_normalizations:
            metrics["clock_separator_normalizations"] = (
                clock_separator_normalizations
            )

        normalized_result = {
            "mappings": normalized_mappings,
            "_metrics": metrics,
        }
        data.clear()
        data.update(normalized_result)

    return validator


_GENERIC_REASON_DENYLIST = {
    "different",
    "more_specific",
    "new_concept",
    "no_equivalent",
    "not_equivalent",
    "none",
}


def _validate_new_reason(reason_str: str) -> None:
    if not isinstance(reason_str, str):
        raise StructuralResponseError("Reason must be a string")
    trimmed = reason_str.strip()
    if len(trimmed) < 12:
        raise StructuralResponseError("New path reason must be at least 12 characters")

    tokens = re.findall(r"[A-Za-z0-9]+", trimmed)
    if len(tokens) < 3:
        raise StructuralResponseError("New path reason must contain at least 3 alphanumeric tokens")

    normalized_reason = re.sub(r"[^A-Za-z0-9]+", "_", trimmed.lower()).strip("_")
    if normalized_reason in _GENERIC_REASON_DENYLIST:
        raise StructuralResponseError(
            f"Generic reason {reason_str!r} is rejected for new path decision"
        )


def validate_extraction(result: dict) -> dict:
    """Deterministic programmatic validation over pruned tag lists."""
    categories = ("who", "what", "when", "where", "why", "extra")

    for category in categories:
        cleaned = []
        seen = set()

        for item in result.get(category, []):
            if not isinstance(item, str):
                continue
            tag = item.strip().lower()

            if tag in FORBIDDEN_EMPTY_TAGS:
                continue

            if tag in seen:
                continue

            validate_final_tag_path(tag)

            cleaned.append(tag)
            seen.add(tag)

        result[category] = cleaned

    return result


def extract_json_with_key(response: str, expected_key: Union[str, list, tuple] = None) -> dict:
    from src.llm.parsing import find_json_objects
    from src.llm.errors import LLMResponseParseError

    parsed_dicts = find_json_objects(response)

    if not parsed_dicts:
        raise LLMResponseParseError("No valid JSON object found in response")

    if expected_key:
        for val in parsed_dicts:
            if isinstance(expected_key, (list, tuple)):
                if any(k in val for k in expected_key):
                    return val
            elif expected_key in val:
                return val

        expected = list(expected_key) if isinstance(expected_key, (list, tuple)) else [expected_key]
        raise StructuralResponseError(f"No JSON object contained expected key(s): {expected}")

    return parsed_dicts[0]
