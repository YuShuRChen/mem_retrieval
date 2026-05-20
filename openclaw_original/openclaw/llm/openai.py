# from openai import OpenAI
#
# from src.llm.base import LLMClient, LLMResponse
#
#
# class OpenAILikeClient(LLMClient):
#     def __init__(self, model: str, base_url: str = None, api_key: str = "EMPTY"):
#         self._client = OpenAI(base_url=base_url, api_key=api_key, )
#         self.model = model
#
#     def generate(self, prompt: str, max_tokens: int = 512, temperature: float = 0.0) -> LLMResponse:
#         resp = self._client.chat.completions.create(
#             model=self.model,
#             messages=[{"role": "user", "content": prompt}],
#             max_tokens=max_tokens,
#             temperature=temperature,
#         )
#         usage = resp.usage
#         return LLMResponse(
#             text=resp.choices[0].message.content or "",
#             prompt_tokens=usage.prompt_tokens,
#             completion_tokens=usage.completion_tokens,
#             prompt=prompt
#         )
