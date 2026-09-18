"""Benchmark-side rendering before the neutral ingestion boundary."""

from dataclasses import dataclass, field
from typing import Any, Mapping, Protocol

from src.benchmarks.contracts import BenchmarkInteraction


@dataclass(frozen=True)
class RenderedInteraction:
    prompt_user_text: str
    prompt_assistant_text: str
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
        return RenderedInteraction(
            prompt_user_text=interaction.user_text,
            prompt_assistant_text=interaction.assistant_text,
            metadata={"renderer": self.name},
        )
