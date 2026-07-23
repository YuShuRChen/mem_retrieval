import json
import time
from typing import Callable, Union, List, Tuple, Protocol, Optional
from pathlib import Path
from dataclasses import dataclass

def _safe_call_cache(method: Callable, *args, **kwargs):
    import inspect
    try:
        sig = inspect.signature(method)
    except Exception:
        return method(*args, **kwargs)
    
    has_var_keyword = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
    if has_var_keyword:
        return method(*args, **kwargs)
        
    valid_kwargs = {}
    for k, v in kwargs.items():
        if k in sig.parameters:
            valid_kwargs[k] = v
    return method(*args, **valid_kwargs)

class StageResponseCache(Protocol):
    def get(self, prompt: str):
        ...

    def put(
        self,
        prompt: str,
        *,
        text: str,
        date: Optional[str],
        prompt_tokens: Optional[int],
        completion_tokens: Optional[int],
    ) -> Path:
        ...

    def update_text(self, prompt: str, text: str) -> None:
        ...

    def delete(self, prompt: str) -> None:
        ...

    def path_for(self, prompt: str) -> Path:
        ...


class FailedResponseRecorder(Protocol):
    def save_failed_response(
        self,
        *,
        cache_path: Path,
        attempt: int,
        text: str,
    ) -> Path:
        ...


@dataclass(frozen=True)
class StageRunResult:
    text: str
    parsed: dict
    cached: bool


class IngestionStageRunner:
    def __init__(
        self,
        *,
        llm,
        cache: StageResponseCache,
        artifact_writer: FailedResponseRecorder,
        structural_failure_tracker,
        log_fn: Callable[[str], None] = print,
        provider_attempts: int = 6,
        validation_attempts: int = 3,
        sleep_fn: Callable[[float], None] = None,
    ):
        self.llm = llm
        self.cache = cache
        self.artifact_writer = artifact_writer
        self.structural_failure_tracker = structural_failure_tracker
        self.log_fn = log_fn
        self.provider_attempts = provider_attempts
        self.validation_attempts = validation_attempts
        self.sleep_fn = sleep_fn or time.sleep

    def run(
        self,
        *,
        stage: str,
        prompt: str,
        expected_keys,
        validator,
        initial_temperature: float = 0.0,
        max_tokens: int = 4096,
        use_cache: bool = True,
        context_log: str = "",
    ) -> StageRunResult:
        from src.methods.tag_graph.ingestion.errors import StructuralResponseError
        from src.methods.tag_graph.ingestion.validation import extract_json_with_key

        prefix = f"[{context_log}] " if context_log else ""
        cache_path = _safe_call_cache(self.cache.path_for, prompt, stage=stage)

        # 1. Cache-hit flow
        if use_cache:
            cached_resp = _safe_call_cache(self.cache.get, prompt, stage=stage)
            if cached_resp is not None:
                try:
                    parsed = extract_json_with_key(cached_resp.text, expected_keys)
                    if validator:
                        validator(parsed, soft=True)
                    cleaned_text = json.dumps(parsed, ensure_ascii=False)
                    if cleaned_text != cached_resp.text:
                        _safe_call_cache(self.cache.update_text, prompt, cleaned_text, stage=stage)
                    self.structural_failure_tracker.reset(stage)
                    return StageRunResult(text=cleaned_text, parsed=parsed, cached=True)
                except Exception:
                    _safe_call_cache(self.cache.delete, prompt, stage=stage)

        temp = initial_temperature
        gen_max_tokens = max_tokens
        validation_failures = 0
        max_validation_retries = self.validation_attempts
        network_failures = 0

        # 2. Live Generation Flow
        while True:
            if self.structural_failure_tracker.is_fatal:
                from src.methods.tag_graph.ingestion.circuit_breaker import FatalRunError
                raise FatalRunError("Fatal run event is set. Aborting LLM request.")

            last_response_text = None
            try:
                from src.llm.retry import generate_with_provider_retry
                from src.llm.errors import LLMAuthenticationError, LLMResponseParseError
                
                response = generate_with_provider_retry(
                    self.llm,
                    prompt,
                    temperature=temp,
                    max_tokens=gen_max_tokens,
                    max_attempts=self.provider_attempts,
                    sleep_fn=self.sleep_fn,
                    on_retry=lambda attempt, max_attempts, exc, wait_seconds: self.log_fn(
                        f"  {prefix}[LLM ATTEMPT FAILED] Attempt {attempt}/{max_attempts} failed: {exc}"
                    )
                )
                last_response_text = response.text
                parsed = extract_json_with_key(response.text, expected_keys)

                is_final_validation = (validation_failures >= max_validation_retries - 1)
                if validator:
                    validator(parsed, soft=is_final_validation)

                cleaned_text = json.dumps(parsed, ensure_ascii=False)
                if use_cache:
                    _safe_call_cache(
                        self.cache.put,
                        prompt,
                        text=cleaned_text,
                        date=response.date,
                        prompt_tokens=response.prompt_tokens,
                        completion_tokens=response.completion_tokens,
                        stage=stage
                    )
                self.structural_failure_tracker.reset(stage)
                return StageRunResult(text=cleaned_text, parsed=parsed, cached=False)
            except Exception as e:
                err_str = f"{e} {type(e).__name__}".lower()

                # Save raw failed response if available
                if last_response_text is not None:
                    try:
                        failed_path = self.artifact_writer.save_failed_response(
                            cache_path=cache_path,
                            attempt=validation_failures + 1,
                            text=last_response_text
                        )
                        self.log_fn(f"  {prefix}[SAVED RAW FAILED RESPONSE] -> {failed_path.name}")
                    except Exception as write_err:
                        self.log_fn(f"  {prefix}[WARNING] Failed to write raw failure response: {write_err}")

                is_local_validation = isinstance(
                    e,
                    (
                        StructuralResponseError,
                        json.JSONDecodeError,
                        ValueError,
                        TypeError,
                        LLMResponseParseError,
                    ),
                )

                if not is_local_validation:
                    if isinstance(e, LLMAuthenticationError) or "unauthorized" in err_str or "401" in err_str or "unauthenticated" in err_str:
                        self.structural_failure_tracker.fatal_event.set()
                        self.log_fn(f"  {prefix}[CRITICAL AUTH/QUOTA ERROR] {e}. Aborting run.")
                        from src.methods.tag_graph.ingestion.circuit_breaker import FatalRunError
                        raise FatalRunError(f"Authentication or quota failure: {e}") from e
                    raise e

                is_structural_err = isinstance(e, StructuralResponseError)

                if is_structural_err:
                    validation_failures += 1
                    self.log_fn(
                        f"  {prefix}[STRUCTURAL ATTEMPT FAILED] Attempt {validation_failures}/{max_validation_retries} failed: {e}")
                    if validation_failures >= max_validation_retries:
                        self.structural_failure_tracker.record_structural_failure(stage)
                        raise e
                    temp = min(1.0, initial_temperature + 0.3 * validation_failures)
                    gen_max_tokens = min(gen_max_tokens * 2, 16384)
                elif isinstance(e, (ValueError, TypeError, json.JSONDecodeError, LLMResponseParseError)):
                    validation_failures += 1
                    self.log_fn(
                        f"  {prefix}[VALIDATION ATTEMPT FAILED] Attempt {validation_failures}/{max_validation_retries} failed: {e}")
                    if validation_failures >= max_validation_retries:
                        raise e
                    # Dynamically increase temperature to encourage valid formatting
                    temp = min(1.0, initial_temperature + 0.3 * validation_failures)
                    if max_tokens >= 8192:
                        gen_max_tokens = min(gen_max_tokens * 2, 32768)

                import random
                wait_time = min(60, 2 ** (network_failures + validation_failures)) + random.uniform(0, 10)
                self.sleep_fn(wait_time)
