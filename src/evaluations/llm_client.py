"""Unified LLM backend for the eval harness.

Three backends:
  - DummyLLMClient: deterministic heuristic, no model. Used to debug the
    pipeline without a GPU.
  - VLLMClient: local in-process vLLM, ideal for Colab.
  - OpenAILikeClient: any OpenAI-compatible endpoint (OpenAI, Together,
    Ollama, vLLM-served, etc.)

Every backend returns (text, prompt_tokens, completion_tokens) so the
TokenMeter can attribute cost per stage.
"""
from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple


# ---------- result type ----------

@dataclass
class LLMResponse:
    text: str
    prompt_tokens: int
    completion_tokens: int
    prompt: Optional[str] = None  # filled by helpers like .answer() so traces can capture it


# ---------- base ----------

class LLMClient:
    """Abstract backend. Subclass and implement .generate()."""

    name: str = "base"

    def generate(self, prompt: str, max_tokens: int = 512, temperature: float = 0.0) -> LLMResponse:
        raise NotImplementedError

    # ---- structured helpers ----

    def extract_5w(self, prompt: str, max_tokens: int = 512) -> Tuple[Dict[str, Any], LLMResponse]:
        """Generate then parse a 5W JSON object. Robust to prefix/suffix prose."""
        resp = self.generate(prompt, max_tokens=max_tokens, temperature=0.0)
        data = _safe_json_loads(resp.text) or _fallback_5w(resp.text)
        return data, resp

    def answer(self, question: str, context: str, max_tokens: int = 256) -> LLMResponse:
        prompt = (
            "You answer questions using ONLY the memory snippets below. "
            "If the memory does not contain the answer, say 'I don't know'.\n\n"
            f"Memory:\n{context if context.strip() else '(empty)'}\n\n"
            f"Question: {question}\nAnswer:"
        )
        resp = self.generate(prompt, max_tokens=max_tokens, temperature=0.0)
        resp.prompt = prompt
        return resp


# ---------- dummy (no model) ----------

class DummyLLMClient(LLMClient):
    """Heuristic-only client. Lets you run the full eval pipeline without
    a GPU to verify wiring + metrics. Answers will be wrong; that's fine
    — use it to confirm Recall@k / latency / token plumbing works."""

    name = "dummy"

    def generate(self, prompt: str, max_tokens: int = 512, temperature: float = 0.0) -> LLMResponse:
        text = ""
        # If the harness asked for 5W extraction, return a stub JSON.
        if "5W" in prompt or '"who"' in prompt:
            text = json.dumps({
                "who": ["#who/me"],
                "what": _guess_what(prompt),
                "when": ["n/a"],
                "where": ["n/a"],
                "why": ["n/a"],
                "summary": _last_user_line(prompt)[:120],
            })
        else:
            text = _last_user_line(prompt)[:200] or "I don't know"
        return LLMResponse(text=text, prompt_tokens=len(prompt) // 4, completion_tokens=len(text) // 4)


def _last_user_line(s: str) -> str:
    for line in reversed(s.splitlines()):
        line = line.strip()
        if line and not line.startswith("###") and ":" not in line[:8]:
            return line
    return s[-200:]


def _guess_what(prompt: str) -> List[str]:
    # Pull the longest >4-char word from the conversation block, lowercased.
    body = prompt.lower()
    words = re.findall(r"[a-z]{5,}", body)
    if not words:
        return ["#what/general"]
    return [f"#what/{max(set(words), key=words.count)}"]


# ---------- vLLM (Colab GPU) ----------

class VLLMClient(LLMClient):
    """Local in-process vLLM. Lazy-imports vllm so the harness loads on
    machines without a GPU."""

    name = "vllm"

    def __init__(
        self,
        model: str = "Qwen/Qwen2.5-7B-Instruct-AWQ",
        quantization: Optional[str] = "awq",
        max_model_len: int = 8192,
        gpu_memory_utilization: float = 0.9,
        dtype: str = "auto",
    ):
        from vllm import LLM, SamplingParams  # lazy
        kwargs: Dict[str, Any] = {
            "model": model,
            "max_model_len": max_model_len,
            "gpu_memory_utilization": gpu_memory_utilization,
            "dtype": dtype,
        }
        if quantization:
            kwargs["quantization"] = quantization
        self._llm = LLM(**kwargs)
        self._SamplingParams = SamplingParams
        self._tokenizer = self._llm.get_tokenizer()
        self.model = model

    def _format_chat(self, prompt: str) -> str:
        # Use the model's chat template if available (Qwen, Llama-3 do).
        msgs = [{"role": "user", "content": prompt}]
        try:
            return self._tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        except Exception:
            return prompt

    def generate(self, prompt: str, max_tokens: int = 512, temperature: float = 0.0) -> LLMResponse:
        formatted = self._format_chat(prompt)
        sp = self._SamplingParams(
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=1.0 if temperature == 0.0 else 0.9,
        )
        out = self._llm.generate([formatted], sp, use_tqdm=False)[0]
        text = out.outputs[0].text
        prompt_tokens = len(out.prompt_token_ids or [])
        completion_tokens = len(out.outputs[0].token_ids or [])
        return LLMResponse(text=text, prompt_tokens=prompt_tokens, completion_tokens=completion_tokens)


# ---------- OpenAI-compatible ----------

class OpenAILikeClient(LLMClient):
    """OpenAI Chat Completions API or any compatible server (Ollama, vLLM
    --serve, Together, etc.)."""

    name = "openai"

    def __init__(self, model: str, base_url: Optional[str] = None, api_key: Optional[str] = None):
        from openai import OpenAI  # lazy
        self._client = OpenAI(
            base_url=base_url or os.environ.get("OPENAI_BASE_URL"),
            api_key=api_key or os.environ.get("OPENAI_API_KEY", "EMPTY"),
        )
        self.model = model

    def generate(self, prompt: str, max_tokens: int = 512, temperature: float = 0.0) -> LLMResponse:
        resp = self._client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=max_tokens,
            temperature=temperature,
        )
        choice = resp.choices[0]
        usage = resp.usage
        return LLMResponse(
            text=choice.message.content or "",
            prompt_tokens=getattr(usage, "prompt_tokens", 0) or 0,
            completion_tokens=getattr(usage, "completion_tokens", 0) or 0,
        )


# ---------- factory ----------

def build_client(kind: str, **kwargs: Any) -> LLMClient:
    kind = kind.lower()
    if kind == "dummy":
        return DummyLLMClient()
    if kind == "vllm":
        return VLLMClient(**kwargs)
    if kind in ("openai", "openai-like", "ollama"):
        return OpenAILikeClient(**kwargs)
    raise ValueError(f"unknown LLM backend: {kind}")


# ---------- helpers ----------

_JSON_BLOCK = re.compile(r"\{.*\}", re.DOTALL)


def _safe_json_loads(text: str) -> Optional[Dict[str, Any]]:
    """Try to parse a JSON object embedded anywhere in text."""
    if not text:
        return None
    try:
        return json.loads(text)
    except Exception:
        pass
    m = _JSON_BLOCK.search(text)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except Exception:
        return None


def _fallback_5w(text: str) -> Dict[str, Any]:
    return {
        "who": ["#who/me"],
        "what": ["#what/general"],
        "when": ["n/a"],
        "where": ["n/a"],
        "why": ["n/a"],
        "summary": (text or "").strip()[:200] or "memory",
    }
