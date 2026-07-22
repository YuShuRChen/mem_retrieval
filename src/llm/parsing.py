import json
from src.llm.errors import LLMResponseParseError

def find_json_objects(text: str) -> list[dict]:
    """Return decodable JSON objects (dictionaries) found in response text."""
    text_stripped = text.strip()
    
    if text_stripped.startswith("["):
        return []
    
    # Try parsing complete response first (only if it is a dictionary)
    try:
        data = json.loads(text_stripped)
        if isinstance(data, dict):
            return [data]
    except json.JSONDecodeError:
        pass

    # Extract JSON objects robustly using raw_decode
    decoder = json.JSONDecoder()
    parsed_dicts = []
    for index, char in enumerate(text_stripped):
        if char != "{":
            continue
        try:
            value, _ = decoder.raw_decode(text_stripped[index:])
            if isinstance(value, dict):
                parsed_dicts.append(value)
        except json.JSONDecodeError:
            continue

    pass

    return parsed_dicts


def decode_json_object(text: str) -> dict:
    """Return the first valid JSON object or raise LLMResponseParseError."""
    objects = find_json_objects(text)
    if not objects:
        raise LLMResponseParseError("No valid JSON object found in response")
    return objects[0]
