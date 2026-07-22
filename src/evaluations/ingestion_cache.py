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
    def __init__(self, case_dir: Path):
        self.case_dir = case_dir

    def path_for(self, prompt: str) -> Path:
        h = hashlib.sha1(prompt.encode("utf-8")).hexdigest()
        return self.case_dir / f"{h}.json"

    def get(self, prompt: str) -> Optional[CachedLLMResponse]:
        p = self.path_for(prompt)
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
    ) -> Path:
        p = self.path_for(prompt)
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

    def delete(self, prompt: str) -> None:
        p = self.path_for(prompt)
        try:
            p.unlink(missing_ok=True)
        except Exception:
            pass

    def update_text(self, prompt: str, cleaned_text: str) -> None:
        p = self.path_for(prompt)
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
