import re
import json
import unicodedata
from typing import Union, List, Tuple, Callable
from src.methods.tag_graph.ingestion.errors import StructuralResponseError
from src.methods.tag_graph.canonical import normalize_tag

ALLOWED_CATEGORIES = {"who", "what", "when", "where", "why", "extra"}
FORBIDDEN_EMPTY_TAGS = {"n/a", "none", "unknown", ""}
_TAG_COMPONENT_RE = re.compile(r"^[a-z0-9][a-z0-9_.-]*$")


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
    """Check exact normalized token sequences in source order."""
    source_tokens = normalize_match_segment(source_text).split()

    raw_evidence = evidence.replace("\u2026", "...")
    raw_parts = re.split(r"\.{2,}", raw_evidence)

    parts = [
        normalize_match_segment(part).split()
        for part in raw_parts
        if normalize_match_segment(part)
    ]

    if not parts:
        return False

    current_position = 0

    for part_tokens in parts:
        found = False
        width = len(part_tokens)

        for index in range(
            current_position,
            len(source_tokens) - width + 1,
        ):
            if source_tokens[index:index + width] == part_tokens:
                current_position = index + width
                found = True
                break

        if not found:
            return False

    return True


def remove_format_characters(text: str) -> str:
    if not text:
        return ""
    return "".join(
        ch for ch in text
        if unicodedata.category(ch) != "Cf"
    )


def normalize_category_name(cat: str) -> str:
    if not isinstance(cat, str):
        return "extra"
    cat_clean = cat.strip().lower()
    if cat_clean not in ALLOWED_CATEGORIES:
        return "extra"
    return cat_clean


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
        category = normalize_category_name(raw_key)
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

    if tag.startswith("/") or tag.endswith("/"):
        raise StructuralResponseError(f"Tag cannot start or end with '/': {tag}")

    if "//" in tag:
        raise StructuralResponseError(f"Tag contains an empty path component: {tag}")

    if tag.startswith("#") or ":" in tag:
        raise StructuralResponseError(f"Tag contains a category prefix: {tag}")

    parts = tag.split("/")

    if not 2 <= len(parts) <= 4:
        raise StructuralResponseError(f"Tag must have depth 2-4: {tag}")

    for part in parts:
        if not _TAG_COMPONENT_RE.fullmatch(part):
            raise StructuralResponseError(f"Invalid tag path syntax: {tag}")

        if part.endswith(".") or ".." in part:
            raise StructuralResponseError(f"Invalid period placement in tag: {tag}")


def validate_category_tag(category: str, tag: str) -> None:
    if category == "where" and tag.startswith(
            ("tool/", "object/", "animal/", "role/", "person/", "vehicle/")
    ):
        raise StructuralResponseError(f"Invalid where tag: {tag}")

    if category == "who" and tag.startswith(
            (
                    "tool/", "object/", "item/", "location/",
                    "place/", "strategy/", "constraint/", "goal/", "reason/",
                    "vehicle/", "food/"
            )
    ):
        raise StructuralResponseError(f"Invalid who tag: {tag}")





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
):
    def validator(data: dict, soft: bool = False) -> None:
        if not isinstance(data, dict):
            raise StructuralResponseError("Concept response must be an object")

        concepts = data.get("concepts")
        # Repair: Single concept object instead of list
        if isinstance(concepts, dict):
            concepts = [concepts]
            data["concepts"] = concepts

        if not isinstance(concepts, list):
            raise StructuralResponseError("Concept response requires a concepts list")

        original_count = len(concepts)
        valid_concepts = []
        malformed_concepts = 0
        history_leaks = 0
        unsupported_concepts = 0
        prefix = f"[{context_log}] " if context_log else ""

        for concept in concepts:
            if not isinstance(concept, dict):
                malformed_concepts += 1
                continue

            concept_type = coerce_text_field(concept.get("type"), allow_scalar=False)
            content = coerce_text_field(concept.get("content"))
            evidence = coerce_text_field(concept.get("evidence"))

            if not concept_type or not content or not evidence:
                malformed_concepts += 1
                continue

            normalized_concept = {
                "type": concept_type,
                "content": content,
                "evidence": evidence
            }

            # 1. Check if evidence is in the current turn
            if check_evidence_in_source(evidence, source_text):
                valid_concepts.append(normalized_concept)
            # 2. Else check if it leaked from the history context
            elif check_evidence_in_source(evidence, history_context):
                history_leaks += 1
                log_fn(f"  {prefix}[STRIPPED] Discarded history leak: {evidence!r}")
                continue
            # 3. Else it is a completely invalid/hallucinated concept
            else:
                unsupported_concepts += 1
                if soft:
                    log_fn(f"  {prefix}[SOFT DISCARD] Discarded invalid concept: {evidence!r}")
                    continue
                else:
                    raise StructuralResponseError(
                        f"Concept evidence is not in source: {evidence!r}"
                    )

        if malformed_concepts and not soft:
            raise StructuralResponseError(
                f"{malformed_concepts} concept(s) have empty or invalid fields"
            )

        if soft:
            # If the model generated concepts but none survived
            if original_count > 0 and len(valid_concepts) == 0:
                # If any failed due to malformation or unsupported/hallucination content
                if malformed_concepts > 0 or unsupported_concepts > 0:
                    log_fn(
                        f"  {prefix}[VALIDATION FAILED] All "
                        f"{original_count} generated concepts were malformed "
                        "or unsupported."
                    )
                    raise StructuralResponseError(
                        "All generated concepts failed validation (malformed or unsupported concepts)"
                    )

        if (
            max_concepts is not None
            and len(valid_concepts) > max_concepts
        ):
            log_fn(
                f"  {prefix}[CONCEPT LIMIT] Retaining first "
                f"{max_concepts} of {len(valid_concepts)} grounded "
                "concepts."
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

        # Normalize category names and transliterate tags in-place
        for mapping in mappings:
            if isinstance(mapping, dict):
                if "category" in mapping:
                    mapping["category"] = normalize_category_name(mapping["category"])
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
            category = mapping.get("category")
            tag = mapping.get("tag")

            if c_id not in expected_ids:
                raise StructuralResponseError(f"Unknown candidate ID: {c_id!r}")
            if c_id in seen_candidate_ids:
                raise StructuralResponseError(f"Duplicate candidate ID: {c_id!r}")
            if category not in ALLOWED_CATEGORIES:
                raise StructuralResponseError(
                    f"Invalid mapping category: {category!r}"
                )
            validate_tag_path(tag)
            validate_category_tag(category, tag)
            candidate_type = str(
                candidate_by_id[c_id].get("type", "")
            ).strip().lower()
            if (
                candidate_type == "preference"
                and tag.startswith("preference/")
            ):
                raise StructuralResponseError(
                    "Preference candidates must map to a semantic base tag; "
                    "the preference index is added after pruning"
                )

            seen_candidate_ids.add(c_id)

        # Require exact coverage (all candidates mapped exactly once)
        if seen_candidate_ids != expected_ids or len(mappings) != len(expected_ids):
            raise StructuralResponseError(
                "Mapping response does not cover all candidates exactly once"
            )

        data["_metrics"] = {
            "proposed": len(mappings),
            "retained": len(mappings),
            "discarded": 0,
            "expected_candidates": len(expected_ids),
            "lost_candidates": 0,
            "lost_candidate_ids": []
        }

    return validator


def validate_pruning_response_generator(proposed_mappings: list):
    def validator(data: dict, soft: bool = False) -> None:
        if not isinstance(data, dict):
            raise StructuralResponseError("Pruning response must be an object")

        mappings = data.get("mappings")
        if isinstance(mappings, str):
            try:
                parsed = json.loads(mappings)
                if isinstance(parsed, (dict, list)):
                    mappings = parsed
            except json.JSONDecodeError:
                pass
        if isinstance(mappings, dict):
            mappings = [mappings]
        if not isinstance(mappings, list):
            raise StructuralResponseError(
                "Pruning response requires a mappings list"
            )

        expected_ids = {
            str(mapping.get("candidate_id", "")).strip()
            for mapping in proposed_mappings
            if str(mapping.get("candidate_id", "")).strip()
        }
        if len(expected_ids) != len(proposed_mappings):
            raise StructuralResponseError(
                "Proposed mappings require unique non-empty candidate IDs"
            )

        candidate_owner: dict[str, tuple[str, str]] = {}
        by_identity: dict[tuple[str, str], dict] = {}

        for mapping in mappings:
            if not isinstance(mapping, dict):
                raise StructuralResponseError(
                    "Pruning mapping entry must be a dictionary"
                )

            raw_ids = mapping.get("candidate_ids")
            if raw_ids is None and "candidate_id" in mapping:
                raw_ids = [mapping.get("candidate_id")]
            elif isinstance(raw_ids, str):
                raw_ids = [raw_ids]
            if not isinstance(raw_ids, list):
                raise StructuralResponseError(
                    "Pruning mapping candidate_ids must be a list"
                )

            candidate_ids = []
            seen_in_mapping = set()
            for raw_id in raw_ids:
                if not isinstance(raw_id, str):
                    raise StructuralResponseError(
                        "Retained candidate IDs must be strings"
                    )
                candidate_id = raw_id.strip()
                if not candidate_id:
                    raise StructuralResponseError(
                        "Pruning mapping requires at least one candidate ID"
                    )
                if candidate_id not in expected_ids:
                    raise StructuralResponseError(
                        f"Unknown retained candidate ID: {candidate_id!r}"
                    )
                if candidate_id not in seen_in_mapping:
                    seen_in_mapping.add(candidate_id)
                    candidate_ids.append(candidate_id)

            if not candidate_ids:
                raise StructuralResponseError(
                    "Pruning mapping requires at least one candidate ID"
                )

            category = normalize_category_name(mapping.get("category"))
            tag = mapping.get("tag")
            if isinstance(tag, str):
                tag = transliterate_tag(tag)
            validate_tag_path(tag)
            validate_category_tag(category, tag)
            tag = normalize_tag(tag)
            identity = (category, tag)

            for candidate_id in candidate_ids:
                previous_identity = candidate_owner.get(candidate_id)
                if previous_identity is not None and previous_identity != identity:
                    raise StructuralResponseError(
                        f"Candidate ID {candidate_id!r} appears in more than "
                        "one final mapping"
                    )
                candidate_owner[candidate_id] = identity

            canonical_mapping = by_identity.setdefault(
                identity,
                {
                    "candidate_ids": [],
                    "category": category,
                    "tag": tag,
                },
            )
            existing_ids = set(canonical_mapping["candidate_ids"])
            canonical_mapping["candidate_ids"].extend(
                candidate_id
                for candidate_id in candidate_ids
                if candidate_id not in existing_ids
            )

        normalized_mappings = list(by_identity.values())
        retained_candidates = len(candidate_owner)

        if proposed_mappings and retained_candidates == 0:
            raise StructuralResponseError(
                "Pruning removed every proposed memory concept"
            )

        proposed_count = len(proposed_mappings)
        final_tag_count = len(normalized_mappings)
        data.clear()
        data["mappings"] = normalized_mappings
        data["_metrics"] = {
            "proposed": proposed_count,
            "retained": retained_candidates,
            "discarded": proposed_count - retained_candidates,
            "final_tags": final_tag_count,
            "merged": retained_candidates - final_tag_count,
        }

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

            # Category-specific type-check constraints
            if category == "where" and tag.startswith(
                    ("tool/", "object/", "animal/", "role/", "person/")
            ):
                continue

            if category == "who" and tag.startswith(
                    ("tool/", "object/", "item/", "location/", "place/", "strategy/", "constraint/", "goal/", "reason/")
            ):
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
