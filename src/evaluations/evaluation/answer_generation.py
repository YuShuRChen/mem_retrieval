from typing import Any, Callable, Optional, Sequence

from src.evaluations.benchmarking.contracts import BenchmarkQuery, RetrievedNote


def build_answer_prompt(
    *,
    question: str,
    notes: Sequence[RetrievedNote],
) -> str:
    """Builds the SQuAD-style context prompt exactly matching baseline behavior."""
    context_parts = []
    for note in notes:
        content = note.text
        lines = content.splitlines()
        body = "\n".join(lines[1:]).strip() if len(lines) > 1 else content
        context_parts.append(f"### Session Segment ({note.filename})\n{body}")

    context = "\n\n".join(context_parts)
    return f"""You are a helpful AI assistant. Answer the user's query using only the retrieved context below.
If the answer cannot be found in the context, say "I don't know" or that you do not have a record of it.
Do not invent information.

<context>
{context}
</context>

Question: {question}
Answer:"""


class PromptedAnswerGenerator:
    """Invokes LLM with formatted context prompt and strips response whitespace."""
    def __init__(
        self,
        *,
        llm: Any,
        prompt_builder: Callable[..., str] = build_answer_prompt,
        cache: Optional[Any] = None,
        log_fn: Callable[[str], None] = print,
    ):
        self.llm = llm
        self.prompt_builder = prompt_builder
        self.cache = cache
        self.log_fn = log_fn

    def generate(
        self,
        *,
        query: BenchmarkQuery,
        retrieved_notes: Sequence[RetrievedNote],
    ) -> str:
        prompt = self.prompt_builder(question=query.question, notes=retrieved_notes)
        resp = self.llm.generate(prompt, max_tokens=256, temperature=0.0)
        return resp.text.strip()
