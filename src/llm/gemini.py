import google.generativeai as genai
from .base import LLMClient, LLMResponse


class Gemini(LLMClient):
    def __init__(self, api_key: str, model_name: str = "gemini-pro"):
        genai.configure(api_key=api_key)
        self.model = genai.GenerativeModel(model_name)

    def generate(self, prompt: str, max_tokens: int = 512, temperature: float = 0.0) -> LLMResponse:
        config = genai.GenerationConfig(max_output_tokens=max_tokens, temperature=temperature)
        response = self.model.generate_content(prompt, generation_config=config)
        return LLMResponse(prompt=prompt, text=response.text, extra_info=response)
