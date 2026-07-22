import json

def build_history_context(
    previous_user_text: str,
    previous_assistant_text: str,
) -> str:
    """Construct previous turn conversation history context."""
    if previous_user_text or previous_assistant_text:
        return f"User: {previous_user_text}\nAssistant: {previous_assistant_text}"
    return "None"


def build_conversation_text(
    user_text: str,
    assistant_text: str,
) -> str:
    """Format turn text to markdown for TagGraph saving."""
    out = f"### User\n{user_text}"
    if assistant_text:
        out += f"\n\n---\n\n### Assistant\n{assistant_text}"
    return out


def prepare_taggraph_response(
    tags: dict[str, list[str]],
) -> str:
    """Prepare raw categorized JSON tags to write to TagGraph."""
    flat_tags = {
        category: tags.get(category, [])
        for category in ("who", "what", "when", "where", "why", "extra")
    }
    flat_tags["summary"] = ""
    return json.dumps(flat_tags, indent=2)
