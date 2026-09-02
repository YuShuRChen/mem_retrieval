"""Prompt-response cache for TagGraph ingestion stages."""

import json
import hashlib
from pathlib import Path
from dataclasses import dataclass
from typing import Optional

@dataclass
class CachedLLMResponse:
    text: str
    date: Optional[str]
    prompt_tokens: Optional[int]
    completion_tokens: Optional[int]

class CasePromptCache:
    def __init__(
        self,
        case_dir: Path,
        *,
        provider: Optional[str] = None,
        model: Optional[str] = None,
        pipeline_version: Optional[str] = None,
        rendering_mode: Optional[str] = None,
    ):
        self.case_dir = case_dir
        self.provider = provider
        self.model = model
        self.pipeline_version = pipeline_version
        self.rendering_mode = rendering_mode

    def path_for(self, prompt: str, stage: Optional[str] = None) -> Path:
        if (
            self.provider is None
        ):
            h = hashlib.sha1(prompt.encode("utf-8")).hexdigest()
            return self.case_dir / f"{h}.json"

        payload = {
            "provider": self.provider or "unknown",
            "model": self.model or "unknown",
            "pipeline_version": self.pipeline_version or "unknown",
            "stage": stage or "unknown",
            "rendering_mode": self.rendering_mode or "unknown",
            "prompt": prompt,
        }
        # Serialize canonically using sorted keys and standard delimiters
        serialized = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
        h = hashlib.sha1(serialized.encode("utf-8")).hexdigest()
        return self.case_dir / f"{h}.json"

    def get(self, prompt: str, stage: Optional[str] = None) -> Optional[CachedLLMResponse]:
        p = self.path_for(prompt, stage=stage)
        if not p.exists():
            return None
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
            # Expect "text" field to be present
            if "text" not in data:
                raise ValueError("Missing text field in cache data")
            return CachedLLMResponse(
                text=data["text"],
                date=data.get("date"),
                prompt_tokens=data.get("prompt_tokens"),
                completion_tokens=data.get("completion_tokens")
            )
        except Exception:
            try:
                p.unlink(missing_ok=True)
            except Exception:
                pass
            return None

    def put(
        self,
        prompt: str,
        *,
        text: str,
        date: Optional[str],
        prompt_tokens: Optional[int],
        completion_tokens: Optional[int],
        stage: Optional[str] = None,
    ) -> Path:
        p = self.path_for(prompt, stage=stage)
        # Ensure directory exists
        p.parent.mkdir(parents=True, exist_ok=True)
        data = {
            "text": text,
            "date": date,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens
        }
        content = json.dumps(data, indent=2, ensure_ascii=False) + "\n"
        temp_path = p.with_suffix(".tmp")
        temp_path.write_text(content, encoding="utf-8")
        temp_path.replace(p)
        return p

    def delete(self, prompt: str, stage: Optional[str] = None) -> None:
        p = self.path_for(prompt, stage=stage)
        try:
            p.unlink(missing_ok=True)
        except Exception:
            pass

    def update_text(self, prompt: str, cleaned_text: str, stage: Optional[str] = None) -> None:
        p = self.path_for(prompt, stage=stage)
        if not p.exists():
            return
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
            data["text"] = cleaned_text
            content = json.dumps(data, indent=2, ensure_ascii=False) + "\n"
            temp_path = p.with_suffix(".tmp")
            temp_path.write_text(content, encoding="utf-8")
            temp_path.replace(p)
        except Exception:
            pass
