import json
from src.llm.errors import DuplicateJSONKeyError, LLMResponseParseError


def _unique_object_pairs(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise DuplicateJSONKeyError(
                f"JSON object contains duplicate key: {key!r}"
            )
        result[key] = value
    return result


def find_json_objects(text: str) -> list[dict]:
    """Return decodable JSON objects (dictionaries) found in response text."""
    text_stripped = text.strip()
    
    if text_stripped.startswith("["):
        return []
    
    # Try parsing complete response first (only if it is a dictionary)
    try:
        data = json.loads(
            text_stripped,
            object_pairs_hook=_unique_object_pairs,
        )
        if isinstance(data, dict):
            return [data]
    except DuplicateJSONKeyError:
        raise
    except json.JSONDecodeError:
        pass

    # Extract JSON objects robustly using raw_decode
    decoder = json.JSONDecoder(object_pairs_hook=_unique_object_pairs)
    parsed_dicts = []
    for index, char in enumerate(text_stripped):
        if char != "{":
            continue
        try:
            value, _ = decoder.raw_decode(text_stripped[index:])
            if isinstance(value, dict):
                parsed_dicts.append(value)
        except DuplicateJSONKeyError:
            raise
        except json.JSONDecodeError:
            continue

    return parsed_dicts


def decode_json_object(text: str) -> dict:
    """Return the first valid JSON object or raise LLMResponseParseError."""
    objects = find_json_objects(text)
    if not objects:
        raise LLMResponseParseError("No valid JSON object found in response")
    return objects[0]
