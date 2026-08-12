import re
import json
import unicodedata
from typing import Union, List, Tuple, Callable
from src.methods.tag_graph.ingestion.errors import StructuralResponseError
from src.methods.tag_graph.canonical import normalize_tag
from src.methods.tag_graph.preference import strip_preference_tag_prefix

ALLOWED_CATEGORIES = {"who", "what", "when", "where", "why", "extra"}
FORBIDDEN_EMPTY_TAGS = {"n/a", "none", "unknown", ""}
_TAG_COMPONENT_RE = re.compile(r"^[a-z0-9][a-z0-9_.-]*$")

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


def _recover_reserved_preference_tag(
    tag: str,
    *,
    candidate_types: list[str],
) -> tuple[str, bool]:
    """Convert a model-invented preference index into an ordinary base tag."""

    base_tag, prefixed = strip_preference_tag_prefix(tag)
    if not prefixed:
        return tag, False
    if not base_tag:
        return base_tag, True

    normalized_types = [
        candidate_type.strip().lower()
        for candidate_type in candidate_types
        if candidate_type.strip()
    ]
    if (
        "/" in base_tag
        or "preference" in normalized_types
    ):
        return base_tag, True

    unique_types = set(normalized_types)
    parent = (
        next(iter(unique_types))
        if len(unique_types) == 1
        else "topic"
    )
    if parent == "claim":
        return f"claim/assistant/{base_tag}", True
    if parent not in ALL_CONCEPT_TYPES or parent == "preference":
        parent = "topic"
    return f"{parent}/{base_tag}", True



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

    tag = tag.strip()

    if not tag:
        raise StructuralResponseError("Tag cannot be empty")

    if tag.lower() in FORBIDDEN_EMPTY_TAGS:
        raise StructuralResponseError(f"Tag cannot be an empty placeholder: {tag}")

    if tag.startswith("/") or tag.endswith("/"):
        raise StructuralResponseError(f"Tag cannot start or end with '/': {tag}")

    if "//" in tag:
        raise StructuralResponseError(f"Tag contains an empty path component: {tag}")

    if tag.startswith("#") or ":" in tag:
        raise StructuralResponseError(f"Tag contains a category prefix: {tag}")

    parts = tag.split("/")

    if not 1 <= len(parts) <= 4:
        raise StructuralResponseError(f"Tag must have depth 1-4: {tag}")

    for part in parts:
        if not _TAG_COMPONENT_RE.fullmatch(part):
            raise StructuralResponseError(f"Invalid tag path syntax: {tag}")

        if part.endswith(".") or ".." in part:
            raise StructuralResponseError(f"Invalid period placement in tag: {tag}")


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
        if not isinstance(data, dict):
            raise StructuralResponseError("Mapping response must be an object")

        mappings = data.get("mappings")

        # Repair: Stringified JSON inside mappings
        if isinstance(mappings, str):
            try:
                parsed_val = json.loads(mappings)
                if isinstance(parsed_val, (dict, list)):
                    mappings = parsed_val
                    data["mappings"] = mappings
            except Exception:
                pass

        # Repair: Single mapping object instead of list
        if isinstance(mappings, dict):
            mappings = [mappings]
            data["mappings"] = mappings

        if not isinstance(mappings, list):
            raise StructuralResponseError("Mapping response requires a mappings list")

        # Pass 3 proposes tags only. Categories come from grounded Pass 1/2
        # candidates and are injected deterministically below.
        for mapping in mappings:
            if isinstance(mapping, dict):
                if "tag" in mapping and isinstance(mapping["tag"], str):
                    mapping["tag"] = transliterate_tag(mapping["tag"])

        candidate_by_id = {
            str(candidate["id"]): candidate
            for candidate in candidates
        }
        expected_ids = set(candidate_by_id)
        seen_candidate_ids = set()

        for mapping in mappings:
            if not isinstance(mapping, dict):
                raise StructuralResponseError("Mapping entry must be a dictionary")

            c_id = str(mapping.get("candidate_id", "")).strip()
            tag = mapping.get("tag")

            if c_id not in expected_ids:
                raise StructuralResponseError(f"Unknown candidate ID: {c_id!r}")
            if c_id in seen_candidate_ids:
                raise StructuralResponseError(f"Duplicate candidate ID: {c_id!r}")
            if not isinstance(tag, str):
                raise StructuralResponseError("Tag must be a string")
            category = normalize_category_strict(
                candidate_by_id[c_id].get("category")
            )
            if category is None:
                raise StructuralResponseError(
                    "Pass 3 received candidate with invalid category"
                )
            mapping["category"] = category
            # The prompt keeps semantic mapping and preference indexing
            # separate. If the model nevertheless emits the reserved prefix,
            # recover its useful intent instead of spending another request.
            cand_type = str(
                candidate_by_id[c_id].get("type", "")
            ).strip().lower()
            recovered_tag, recovered = _recover_reserved_preference_tag(
                tag,
                candidate_types=[cand_type],
            )
            mapping["tag"] = recovered_tag
            if recovered:
                mapping["_recovered_reserved_preference_prefix"] = True
            validate_tag_path(mapping["tag"])
            seen_candidate_ids.add(c_id)






        # Require exact coverage (all candidates mapped exactly once)
        if seen_candidate_ids != expected_ids or len(mappings) != len(expected_ids):
            raise StructuralResponseError(
                "Mapping response does not cover all candidates exactly once"
            )

        recovered_reserved_prefixes = sum(
            bool(mapping.pop(
                "_recovered_reserved_preference_prefix",
                False,
            ))
            for mapping in mappings
        )
        metrics = {
            "proposed": len(mappings),
            "retained": len(mappings),
            "discarded": 0,
            "expected_candidates": len(expected_ids),
            "lost_candidates": 0,
            "lost_candidate_ids": [],
        }
        if recovered_reserved_prefixes:
            metrics["recovered_reserved_preference_prefixes"] = (
                recovered_reserved_prefixes
            )
        data["_metrics"] = metrics

    return validator


def validate_pruning_response_generator(proposed_mappings: list):
    def validator(data: dict, soft: bool = False) -> None:
        del soft
        if not isinstance(data, dict):
            raise StructuralResponseError(
                "Consolidation response must be an object"
            )

        expected_by_id = {}
        candidate_positions = {}
        for position, proposed in enumerate(proposed_mappings):
            if not isinstance(proposed, dict):
                raise StructuralResponseError(
                    "Proposed mappings must be objects"
                )
            candidate_id = str(proposed.get("candidate_id", "")).strip()
            if not candidate_id or candidate_id in expected_by_id:
                raise StructuralResponseError(
                    "Proposed mappings require unique non-empty candidate IDs"
                )
            expected_by_id[candidate_id] = proposed
            candidate_positions[candidate_id] = position

        mappings = data.get("mappings")
        if isinstance(mappings, str):
            try:
                mappings = json.loads(mappings)
            except json.JSONDecodeError as error:
                raise StructuralResponseError(
                    "Consolidation mappings are not valid JSON"
                ) from error

        raw_groups = []
        if isinstance(mappings, dict):
            raw_groups = [
                (tag, candidate_ids)
                for tag, candidate_ids in mappings.items()
            ]
        elif isinstance(mappings, list):
            # Canonical cached results use the normalized internal list shape.
            for mapping in mappings:
                if not isinstance(mapping, dict):
                    raise StructuralResponseError(
                        "Cached consolidation mappings must be objects"
                    )
                raw_groups.append((
                    mapping.get("tag"),
                    mapping.get("candidate_ids"),
                ))
        else:
            raise StructuralResponseError(
                "Consolidation response requires a mappings list or object"
            )

        candidate_owner: dict[str, str] = {}
        ids_by_tag: dict[str, list[str]] = {}
        recovered_reserved_prefixes = 0
        for raw_tag, raw_ids in raw_groups:

            if not isinstance(raw_tag, str):
                raise StructuralResponseError("Tag must be a string")
            raw_tag = transliterate_tag(raw_tag)

            if isinstance(raw_ids, str):
                raw_ids = [raw_ids]
            if not isinstance(raw_ids, list) or not raw_ids:
                raise StructuralResponseError(
                    f"Final tag {raw_tag!r} requires at least one candidate ID"
                )

            candidate_ids = []
            candidate_types = []
            for raw_id in raw_ids:
                if not isinstance(raw_id, str):
                    raise StructuralResponseError(
                        "Consolidated candidate IDs must be strings"
                    )
                candidate_id = raw_id.strip()
                if candidate_id not in expected_by_id:
                    raise StructuralResponseError(
                        f"Unknown consolidated candidate ID: {candidate_id!r}"
                    )
                if candidate_id in candidate_owner:
                    raise StructuralResponseError(
                        f"Candidate ID {candidate_id!r} appears more than once"
                    )
                if candidate_id in candidate_ids:
                    raise StructuralResponseError(
                        f"Candidate ID {candidate_id!r} appears more than once"
                    )
                candidate_ids.append(candidate_id)

                cand_type = str(
                    expected_by_id[candidate_id].get("candidate_type")
                    or expected_by_id[candidate_id].get("type")
                    or ""
                ).strip().lower()
                candidate_types.append(cand_type)
            tag, recovered = _recover_reserved_preference_tag(
                raw_tag,
                candidate_types=candidate_types,
            )
            if recovered:
                recovered_reserved_prefixes += 1
            validate_tag_path(tag)
            tag = normalize_tag(tag)
            group_ids = ids_by_tag.setdefault(tag, [])
            for candidate_id in candidate_ids:
                candidate_owner[candidate_id] = tag
                group_ids.append(candidate_id)

        missing_ids = set(expected_by_id) - set(candidate_owner)
        if missing_ids:
            raise StructuralResponseError(
                "Consolidation did not assign every candidate ID exactly once: "
                f"{sorted(missing_ids)}"
            )

        normalized_mappings = []
        for tag, candidate_ids in ids_by_tag.items():
            ordered_ids = sorted(
                candidate_ids,
                key=candidate_positions.__getitem__,
            )
            categories = []
            for candidate_id in ordered_ids:
                category = normalize_category_strict(
                    expected_by_id[candidate_id].get("category")
                )
                if category is None:
                    raise StructuralResponseError(
                        "Pass 4 received candidate with invalid category"
                    )
                if category not in categories:
                    categories.append(category)

            normalized_mapping = {
                "candidate_ids": ordered_ids,
                "categories": categories,
                "tag": tag,
            }
            normalized_mappings.append(normalized_mapping)

        normalized_mappings.sort(
            key=lambda mapping: min(
                candidate_positions[candidate_id]
                for candidate_id in mapping["candidate_ids"]
            )
        )

        proposed_count = len(proposed_mappings)
        final_tag_count = len(normalized_mappings)
        data.clear()
        data["mappings"] = normalized_mappings
        metrics = {
            "proposed": proposed_count,
            "retained": proposed_count,
            "discarded": 0,
            "final_tags": final_tag_count,
            "merged": proposed_count - final_tag_count,
        }
        if recovered_reserved_prefixes:
            metrics["recovered_reserved_preference_prefixes"] = (
                recovered_reserved_prefixes
            )
        data["_metrics"] = metrics

    return validator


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
