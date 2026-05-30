from typing import Dict, List, Union

import google.generativeai as genai
from datetime import datetime

from .base import LLMClient, LLMResponse, format_prompt


class Gemini(LLMClient):
    def __init__(self, api_key: str, model_name: str = "gemini-flash-latest"):
        genai.configure(api_key=api_key)
        self.model = genai.GenerativeModel(model_name)

    def generate(self, prompt: Union[str, List[Dict[str, str]]],
                 max_tokens: int = 2048, temperature: float = 0.0, **kwargs) -> LLMResponse:
        full_prompt = format_prompt(prompt)
        config = genai.GenerationConfig(
            max_output_tokens=max_tokens, 
            temperature=temperature,
            response_mime_type="application/json",
            **kwargs
        )
        response = self.model.generate_content(full_prompt, generation_config=config)
        response_metadata = response.usage_metadata
        prompt_tokens = response_metadata.prompt_token_count
        completion_tokens = response_metadata.candidates_token_count
        return LLMResponse(prompt=full_prompt, text=response.text, date=datetime.now().isoformat(),
                           prompt_tokens=prompt_tokens, completion_tokens=completion_tokens, extra_info=response)
