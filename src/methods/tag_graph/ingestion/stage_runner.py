import json
import time
from typing import Callable, Protocol, Optional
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

    def put(self, prompt: str, *, text: str, date: Optional[str],
            prompt_tokens: Optional[int], completion_tokens: Optional[int]) -> Path:
        ...

    def update_text(self, prompt: str, text: str) -> None:
        ...

    def delete(self, prompt: str) -> None:
        ...

    def path_for(self, prompt: str) -> Path:
        ...


class FailedResponseRecorder(Protocol):
    def save_failed_response(self, *, cache_path: Path, attempt: int, text: str) -> Path:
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
            progress_callback: Callable[..., None] | None = None,
    ):
        self.llm = llm
        self.cache = cache
        self.artifact_writer = artifact_writer
        self.structural_failure_tracker = structural_failure_tracker
        self.log_fn = log_fn
        self.provider_attempts = provider_attempts
        self.validation_attempts = validation_attempts
        self.sleep_fn = sleep_fn or time.sleep
        self.progress_callback = progress_callback

    def _report_attempt(
        self,
        stage: str,
        attempt_kind: str,
        current: int,
        maximum: int,
    ) -> None:
        if self.progress_callback is not None:
            self.progress_callback(
                stage,
                attempt_kind,
                current,
                maximum,
            )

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
            request_label: str | None = None,
            soft_final_validation: bool = False,
    ) -> StageRunResult:
        from src.methods.tag_graph.ingestion.errors import StructuralResponseError
        from src.methods.tag_graph.ingestion.validation import extract_json_with_key
        from src.llm.errors import (
            LLMAuthenticationError,
            LLMResponseParseError,
        )

        prefix = f"[{context_log}] " if context_log else ""
        logged_request = request_label or stage
        cache_path = _safe_call_cache(self.cache.path_for, prompt, stage=stage)

        # 1. Cache-hit flow
        if use_cache:
            cached_resp = _safe_call_cache(self.cache.get, prompt, stage=stage)
            if cached_resp is not None:
                try:
                    parsed = extract_json_with_key(cached_resp.text, expected_keys)
                    if validator:
                        validator(parsed, soft=soft_final_validation)
                    cleaned_text = json.dumps(parsed, ensure_ascii=False)
                    if cleaned_text != cached_resp.text:
                        _safe_call_cache(self.cache.update_text, prompt, cleaned_text, stage=stage)
                    return StageRunResult(text=cleaned_text, parsed=parsed, cached=True)
                except (
                    StructuralResponseError,
                    LLMResponseParseError,
                    json.JSONDecodeError,
                ):
                    _safe_call_cache(self.cache.delete, prompt, stage=stage)

        temp = initial_temperature
        gen_max_tokens = max_tokens
        validation_failures = 0
        max_validation_retries = self.validation_attempts
        # 2. Live Generation Flow
        while True:
            self.structural_failure_tracker.raise_if_fatal()
            self._report_attempt(
                stage,
                "provider_attempt",
                1,
                self.provider_attempts,
            )

            from src.llm.retry import generate_with_provider_retry

            try:
                validation_attempt = validation_failures + 1

                def on_provider_attempt_start(
                    attempt,
                    max_attempts,
                ):
                    self.log_fn(
                        f"  {prefix}[LLM REQUEST START] "
                        f"request={logged_request} "
                        f"provider_attempt={attempt}/{max_attempts} "
                        f"validation_attempt={validation_attempt}/"
                        f"{max_validation_retries} "
                        f"prompt_chars={len(prompt)} "
                        f"max_output_tokens={gen_max_tokens} "
                        f"temperature={temp:.2f}"
                    )

                def on_provider_attempt_success(
                    attempt,
                    max_attempts,
                    response,
                    elapsed_seconds,
                ):
                    prompt_tokens = (
                        response.prompt_tokens
                        if response.prompt_tokens is not None
                        else "unknown"
                    )
                    completion_tokens = (
                        response.completion_tokens
                        if response.completion_tokens is not None
                        else "unknown"
                    )
                    self.log_fn(
                        f"  {prefix}[LLM REQUEST RESULT] "
                        f"request={logged_request} "
                        f"provider_attempt={attempt}/{max_attempts} "
                        f"validation_attempt={validation_attempt}/"
                        f"{max_validation_retries} "
                        f"outcome=success "
                        f"elapsed_seconds={elapsed_seconds:.3f} "
                        f"input_tokens={prompt_tokens} "
                        f"output_tokens={completion_tokens} "
                        f"response_chars={len(response.text or '')}"
                    )

                def on_provider_attempt_error(
                    attempt,
                    max_attempts,
                    error,
                    elapsed_seconds,
                    classification,
                    will_retry,
                    wait_seconds,
                ):
                    error_text = " ".join(
                        str(error).splitlines()
                    )[:500]
                    wait_field = (
                        f" retry_wait_seconds={wait_seconds:.3f}"
                        if wait_seconds is not None
                        else ""
                    )
                    self.log_fn(
                        f"  {prefix}[LLM REQUEST ERROR] "
                        f"request={logged_request} "
                        f"provider_attempt={attempt}/{max_attempts} "
                        f"validation_attempt={validation_attempt}/"
                        f"{max_validation_retries} "
                        f"outcome=error "
                        f"elapsed_seconds={elapsed_seconds:.3f} "
                        f"error_type={type(error).__name__} "
                        f"classification={classification} "
                        f"retrying={str(will_retry).lower()}"
                        f"{wait_field} "
                        f"error={json.dumps(error_text, ensure_ascii=False)}"
                    )

                def on_provider_retry(
                    attempt,
                    max_attempts,
                    exc,
                    wait_seconds,
                ):
                    self._report_attempt(
                        stage,
                        "provider_attempt",
                        min(attempt + 1, max_attempts),
                        max_attempts,
                    )

                response = generate_with_provider_retry(
                    self.llm,
                    prompt,
                    temperature=temp,
                    max_tokens=gen_max_tokens,
                    max_attempts=self.provider_attempts,
                    sleep_fn=self.sleep_fn,
                    on_retry=on_provider_retry,
                    on_attempt_start=on_provider_attempt_start,
                    on_attempt_success=on_provider_attempt_success,
                    on_attempt_error=on_provider_attempt_error,
                )
                self.structural_failure_tracker.raise_if_fatal()
            except Exception as error:
                err_str = f"{error} {type(error).__name__}".lower()
                if (
                    isinstance(error, LLMAuthenticationError)
                    or "unauthorized" in err_str
                    or "401" in err_str
                    or "unauthenticated" in err_str
                ):
                    self.log_fn(
                        f"  {prefix}[CRITICAL AUTH/QUOTA ERROR] "
                        f"{error}. Aborting run."
                    )
                    from src.methods.tag_graph.ingestion.circuit_breaker import FatalRunError
                    fatal_error = FatalRunError(
                        f"Authentication or quota failure: {error}"
                    )
                    self.structural_failure_tracker.set_fatal(fatal_error)
                    raise fatal_error from error
                raise

            try:
                parsed = extract_json_with_key(response.text, expected_keys)

                is_final_validation = (
                    validation_failures >= max_validation_retries - 1
                )
                if validator:
                    validator(
                        parsed,
                        soft=(
                            soft_final_validation
                            and is_final_validation
                        ),
                    )

                cleaned_text = json.dumps(parsed, ensure_ascii=False)
                self.structural_failure_tracker.raise_if_fatal()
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
                return StageRunResult(text=cleaned_text, parsed=parsed, cached=False)
            except (
                StructuralResponseError,
                LLMResponseParseError,
                json.JSONDecodeError,
            ) as error:
                try:
                    failed_path = self.artifact_writer.save_failed_response(
                        cache_path=cache_path,
                        attempt=validation_failures + 1,
                        text=response.text,
                    )
                    self.log_fn(
                        f"  {prefix}[SAVED RAW FAILED RESPONSE] "
                        f"-> {failed_path.name}"
                    )
                except Exception as write_err:
                    self.log_fn(
                        f"  {prefix}[WARNING] Failed to write raw failure "
                        f"response: {write_err}"
                    )

                validation_failures += 1
                self.log_fn(
                    f"  {prefix}[STRUCTURAL ATTEMPT FAILED] Attempt "
                    f"{validation_failures}/{max_validation_retries} failed: "
                    f"{error}"
                )
                if validation_failures >= max_validation_retries:
                    structural_error = (
                        error
                        if isinstance(error, StructuralResponseError)
                        else StructuralResponseError(
                            f"{stage} response failed structural validation: "
                            f"{error}"
                        )
                    )
                    self.structural_failure_tracker.record_structural_failure(
                        stage
                    )
                    if structural_error is error:
                        raise
                    raise structural_error from error

                self._report_attempt(
                    stage,
                    "validation_attempt",
                    validation_failures + 1,
                    max_validation_retries,
                )

                temp = min(
                    1.0,
                    initial_temperature + 0.3 * validation_failures,
                )
                if isinstance(
                    error,
                    (
                        StructuralResponseError,
                        LLMResponseParseError,
                        json.JSONDecodeError,
                    ),
                ):
                    gen_max_tokens = min(gen_max_tokens * 2, 16384)

                import random
                wait_time = min(
                    60,
                    2 ** validation_failures,
                ) + random.uniform(0, 10)
                self.sleep_fn(wait_time)
