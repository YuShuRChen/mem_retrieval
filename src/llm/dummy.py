import json
import re
from typing import Dict, List, Union

from datetime import datetime

from .base import LLMClient, LLMResponse


def _json_after_marker(prompt: str, marker: str):
    """Decode the first JSON value after the final prompt section marker."""

    if marker not in prompt:
        return None
    section = prompt.rsplit(marker, 1)[-1].lstrip()
    try:
        value, _end = json.JSONDecoder().raw_decode(section)
        return value
    except (json.JSONDecodeError, TypeError):
        return None


class DummyLLMClient(LLMClient):
    def __init__(self, model_name: str = "dummy"):
        self._model_name = model_name

    @property
    def model_name(self) -> str:
        return self._model_name

    def generate(self, prompt: Union[str, List[Dict[str, str]]], **kwargs) -> LLMResponse:
        full_prompt = str(prompt).replace("\r\n", "\n")
        normalized_prompt = re.sub(r"\s+", " ", full_prompt.upper())

        if "COMMUNICATED IN THE CURRENT USER TURN" in normalized_prompt:
            parts = full_prompt.split("Current user turn:\n")
            if len(parts) < 2:
                parts = full_prompt.split("Current user turn:")
            user_text = parts[-1].strip() if len(parts) > 1 else ""
            if "Current assistant turn:" in user_text:
                user_text = user_text.split("Current assistant turn:")[0].strip()
            words = re.findall(r'\w+', user_text)
            evidence = words[0] if words else "default"
            text = json.dumps({
                "concepts": [
                    {
                        "type": "fact",
                        "category": "what",
                        "content": "user upgraded internet speed to 500 mbps",
                        "evidence": evidence
                    }
                ]
            })
        elif "COMMUNICATED IN THE CURRENT ASSISTANT TURN" in normalized_prompt:
            parts = full_prompt.split("Current assistant turn:\n")
            if len(parts) < 2:
                parts = full_prompt.split("Current assistant turn:")
            assist_text = parts[-1].strip() if len(parts) > 1 else ""
            words = re.findall(r'\w+', assist_text)
            evidence = words[0] if words else "default"
            text = json.dumps({
                "concepts": [
                    {
                        "type": "recommendation",
                        "category": "what",
                        "content": "assistant recommended networkx",
                        "evidence": evidence
                    }
                ]
            })
        elif "MAP EVERY SUPPLIED MEMORY CANDIDATE" in normalized_prompt:
            candidates = _json_after_marker(
                full_prompt,
                "Memory candidates:\n",
            )
            seen_ids = []
            for candidate in candidates if isinstance(candidates, list) else []:
                cid = (
                    str(candidate.get("id", "")).strip()
                    if isinstance(candidate, dict)
                    else ""
                )
                if cid and cid not in seen_ids:
                    seen_ids.append(cid)
            mappings = []
            for cid in seen_ids:
                tag = "software/networkx" if cid.startswith("a") else "internet/speed"
                mappings.append({
                    "candidate_id": cid,
                    "tag": tag
                })
            text = json.dumps({"mappings": mappings})
        elif "RESOLVING A GROUP OF SEMANTICALLY RELATED PROPOSED TAGS" in normalized_prompt:
            candidates = _json_after_marker(
                full_prompt,
                "### Grounded Candidates\n",
            )
            resolutions = []
            if isinstance(candidates, list):
                for cand in candidates:
                    if isinstance(cand, dict) and "candidate_id" in cand:
                        c_id = cand["candidate_id"]
                        tag = cand.get("tag", "activity/generic")
                        resolutions.append({
                            "candidate_ids": [c_id],
                            "decision": "retain_proposed",
                            "reason": f"retaining proposed tag {tag} for candidate {c_id}",
                            "tag": tag,
                        })
            text = json.dumps({"resolutions": resolutions})
        else:
            text = "A dummy response"
            
        return LLMResponse(prompt=full_prompt, text=text, date=datetime.now().isoformat())
