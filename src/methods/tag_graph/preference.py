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
