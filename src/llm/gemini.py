import google.generativeai as genai
from src.llm.base import LLMClient, LLMResponse


class Gemini(LLMClient):
    def __init__(self, api_key: str, model_name: str = "gemini-pro"):
        genai.configure(api_key=api_key)
        self.model = genai.GenerativeModel(model_name)

    def generate(self, prompt: str, max_tokens: int = 512, temperature: float = 0.0) -> LLMResponse:
        config = genai.GenerationConfig(max_output_tokens=max_tokens, temperature=temperature)
        response = self.model.generate_content(prompt, generation_config=config)
        return LLMResponse(
            text=response.text,
            prompt_tokens=response.usage_metadata.prompt_token_count,
            completion_tokens=response.usage_metadata.total_token_count,
            prompt=prompt
        )
