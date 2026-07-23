import json
import re
from typing import Dict, List, Union

from datetime import datetime

from .base import LLMClient, LLMResponse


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
                        "content": "assistant recommended networkx",
                        "evidence": evidence
                    }
                ]
            })
        elif "MAP EVERY SUPPLIED MEMORY CANDIDATE" in normalized_prompt:
            ids = re.findall(r'"id":\s*"(\w+)"', full_prompt)
            seen_ids = []
            for cid in ids:
                if cid not in seen_ids and (cid.startswith("u") or cid.startswith("a")):
                    seen_ids.append(cid)
            mappings = []
            for cid in seen_ids:
                tag = "software/networkx" if cid.startswith("a") else "internet/speed"
                mappings.append({
                    "candidate_id": cid,
                    "category": "what",
                    "tag": tag
                })
            text = json.dumps({"mappings": mappings})
        elif "CONVERT THE PROPOSED CONCEPT-TO-TAG" in normalized_prompt or "CONVERT THE PROPOSED" in normalized_prompt:
            text = json.dumps({
                "who": [],
                "what": ["internet/speed", "software/networkx"],
                "when": [],
                "where": [],
                "why": [],
                "extra": []
            })
        else:
            text = "A dummy response"
            
        return LLMResponse(prompt=full_prompt, text=text, date=datetime.now().isoformat())
