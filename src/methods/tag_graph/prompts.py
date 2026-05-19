from typing import Tuple, List

EXTRACTION_PROMPT = """
Extract the 5Ws from the following text:
Return strictly JSON with keys: who, what, when, where, why, summary. 
Existing Ontology Tags (Reference):
{tags}

Text: {text}
"""


def format_extraction_prompt(text: str, tags: list[str]) -> str:
    tags_string = ", ".join(tags) if tags else "n/a"
    return EXTRACTION_PROMPT.format(text=text, tags=tags_string)


def format_response(response: str) -> Tuple[List[Tuple[str, str]], str]:
    pass
