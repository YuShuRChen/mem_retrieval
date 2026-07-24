from dataclasses import dataclass, field
from typing import Any, Mapping, Protocol

from src.evaluations.benchmarking.contracts import BenchmarkInteraction


@dataclass(frozen=True)
class RenderedInteraction:
    prompt_user_text: str
    prompt_assistant_text: str
    history_entry: str
    conversation_text: str
    metadata: Mapping[str, Any] = field(default_factory=dict)


class InteractionRenderer(Protocol):
    name: str

    def render(
        self,
        interaction: BenchmarkInteraction,
    ) -> RenderedInteraction:
        ...


class DefaultInteractionRenderer:
    name = "default"

    def render(self, interaction: BenchmarkInteraction) -> RenderedInteraction:
        # Re-use existing formatting functions to guarantee byte-for-byte parity
        from src.evaluations.ingestion.formatting import build_history_context, build_conversation_text

        prompt_user_text = interaction.user_text
        prompt_assistant_text = interaction.assistant_text

        history_entry = build_history_context(prompt_user_text, prompt_assistant_text)
        conversation_text = build_conversation_text(prompt_user_text, prompt_assistant_text)

        return RenderedInteraction(
            prompt_user_text=prompt_user_text,
            prompt_assistant_text=prompt_assistant_text,
            history_entry=history_entry,
            conversation_text=conversation_text,
            metadata={"renderer": self.name}
        )
