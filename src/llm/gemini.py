from typing import Dict, List, Union

import google.generativeai as genai
from datetime import datetime
from google.api_core.exceptions import DeadlineExceeded, ResourceExhausted
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception, retry_if_exception_type

from .base import LLMClient, LLMResponse, format_prompt


class Gemini(LLMClient):
    def __init__(self, api_key: str, model_name: str = "gemini-3.5-flash"):
        genai.configure(api_key=api_key)
        self.model = genai.GenerativeModel(model_name)

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=4, max=10), retry=retry_if_exception_type((DeadlineExceeded, ResourceExhausted)))
    def generate(self, prompt: Union[str, List[Dict[str, str]]],
                 max_tokens: int = 2048, temperature: float = 0.0, **kwargs) -> LLMResponse:
        full_prompt = format_prompt(prompt)
        config = genai.GenerationConfig(
            max_output_tokens=max_tokens, 
            temperature=temperature,
            response_mime_type="application/json",
            **kwargs
        )
        response = self.model.generate_content(full_prompt, generation_config=config, request_options={"timeout": 120})
        response_metadata = response.usage_metadata
        prompt_tokens = response_metadata.prompt_token_count
        completion_tokens = response_metadata.candidates_token_count
        return LLMResponse(prompt=full_prompt, text=response.text, date=datetime.now().isoformat(),
                           prompt_tokens=prompt_tokens, completion_tokens=completion_tokens, extra_info=response)
