"""Preference-index tag helpers shared by ingestion and retrieval."""

PREFERENCE_CANDIDATE_TYPE = "preference"
PREFERENCE_TAG_ROOT = "preference"
PREFERENCE_TAG_PREFIX = f"{PREFERENCE_TAG_ROOT}/"


def is_preference_tag(tag: str) -> bool:
    normalized = str(tag).strip().lower()
    return (
        normalized == PREFERENCE_TAG_ROOT
        or normalized.startswith(PREFERENCE_TAG_PREFIX)
    )


def to_preference_tag(tag: str) -> str:
    normalized = str(tag).strip().lower()
    if is_preference_tag(normalized):
        return normalized
    return f"{PREFERENCE_TAG_PREFIX}{normalized}"


def strip_preference_tag_prefix(tag: str) -> tuple[str, bool]:
    """Return the semantic base path and whether a preference prefix existed."""

    normalized = str(tag).strip().lower()
    if normalized == PREFERENCE_TAG_ROOT:
        return "", True
    if normalized.startswith(PREFERENCE_TAG_PREFIX):
        return normalized[len(PREFERENCE_TAG_PREFIX):], True
    return normalized, False
