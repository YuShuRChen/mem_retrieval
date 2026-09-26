"""Benchmark-specific conversion into neutral ingestion inputs."""

from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType
from typing import Callable, Mapping, Sequence

from src.benchmarks.contracts import BenchmarkCase, BenchmarkInteraction
from src.benchmarks.locomo_rendering import LocomoInteractionRenderer
from src.benchmarks.ingestion_rendering import (
    DefaultInteractionRenderer,
    InteractionRenderer,
)
from src.benchmarks.note_identity import resolve_note_ordinal
from src.benchmarks.longmemeval import LONGMEMEVAL_MESSAGE_NORMALIZATION_VERSION
from src.ingestion.contracts import (
    IngestionCaseInput,
    IngestionMessage,
    IngestionTurnInput,
)

RendererFactory = Callable[[str], InteractionRenderer]
InputModalityResolver = Callable[[str], str]


def render_interaction_messages(
    interaction: BenchmarkInteraction,
    renderer: InteractionRenderer,
) -> tuple[tuple[IngestionMessage, ...], dict]:
    """Render one interaction into neutral messages plus merged metadata.

    Shared by normal case ingestion and by read-only audit tooling that needs
    to reconstruct the same messages/metadata TagGraph's own formatting
    module (build_history_entry/build_stored_note_text) consumes.
    """
    rendered = renderer.render(interaction)
    messages = []
    if rendered.prompt_user_text:
        messages.append(
            IngestionMessage(role="user", content=rendered.prompt_user_text)
        )
    if rendered.prompt_assistant_text:
        messages.append(
            IngestionMessage(
                role="assistant", content=rendered.prompt_assistant_text
            )
        )
    metadata = {**dict(interaction.metadata), **dict(rendered.metadata)}
    return tuple(messages), metadata


@dataclass(frozen=True)
class PreparedIngestionInput:
    """Result of resolving a rendering mode exactly once and normalizing cases."""

    cases: tuple[IngestionCaseInput, ...]
    source_identity: Mapping[str, object]


@dataclass(frozen=True)
class BenchmarkIngestionProfile:
    """Convert benchmark cases into method-independent ingestion inputs."""

    benchmark: str
    renderer_factory: RendererFactory
    input_modality_resolver: InputModalityResolver
    source_normalization_version: str
    default_rendering_mode: str = "default"
    supported_rendering_modes: tuple[str, ...] = ("default",)

    def resolve_rendering_mode(self, requested_mode: str | None) -> str:
        mode = requested_mode
        if not mode or (
            mode == "default" and mode not in self.supported_rendering_modes
        ):
            mode = self.default_rendering_mode
        if mode not in self.supported_rendering_modes:
            raise ValueError(
                f"Unsupported rendering mode {mode!r} for benchmark "
                f"{self.benchmark!r}. Supported: {self.supported_rendering_modes}"
            )
        return mode

    def _normalize_cases(
        self,
        cases: Sequence[BenchmarkCase],
        *,
        resolved_mode: str,
        artifact_name_for: Callable[[BenchmarkCase], str],
    ) -> tuple[IngestionCaseInput, ...]:
        renderer = self.renderer_factory(resolved_mode)
        normalized_cases: list[IngestionCaseInput] = []
        for case in cases:
            turns: list[IngestionTurnInput] = []
            day_counters = {}
            for interaction in case.interactions:
                messages, metadata = render_interaction_messages(
                    interaction, renderer
                )
                precise_timestamp = bool(
                    interaction.metadata.get("timestamp_is_precise", False)
                )
                turns.append(
                    IngestionTurnInput(
                        turn_id=str(interaction.interaction_id),
                        source_id=str(interaction.source_id),
                        session_id=interaction.session_id,
                        messages=messages,
                        occurred_on=interaction.note_date,
                        occurred_at=(
                            interaction.occurred_at
                            if precise_timestamp
                            else None
                        ),
                        ordinal=resolve_note_ordinal(
                            interaction,
                            day_counters,
                        ),
                        metadata=metadata,
                    )
                )
            normalized_cases.append(
                IngestionCaseInput(
                    source=self.benchmark,
                    case_id=str(case.case_id),
                    artifact_name=artifact_name_for(case),
                    display_name=case.display_name,
                    turns=tuple(turns),
                    metadata=dict(case.metadata),
                )
            )
        return tuple(normalized_cases)

    def to_ingestion_inputs(
        self,
        cases: Sequence[BenchmarkCase],
        *,
        rendering_mode: str | None,
        artifact_name_for: Callable[[BenchmarkCase], str],
    ) -> tuple[IngestionCaseInput, ...]:
        return self._normalize_cases(
            cases,
            resolved_mode=self.resolve_rendering_mode(rendering_mode),
            artifact_name_for=artifact_name_for,
        )

    def prepare_ingestion(
        self,
        cases: Sequence[BenchmarkCase],
        *,
        requested_rendering_mode: str | None,
        artifact_name_for: Callable[[BenchmarkCase], str],
    ) -> PreparedIngestionInput:
        """Resolve the rendering mode exactly once and normalize cases against it."""
        resolved_mode = self.resolve_rendering_mode(requested_rendering_mode)
        normalized_cases = self._normalize_cases(
            cases,
            resolved_mode=resolved_mode,
            artifact_name_for=artifact_name_for,
        )
        return PreparedIngestionInput(
            cases=normalized_cases,
            source_identity=MappingProxyType(
                {
                    "rendering_mode": resolved_mode,
                    "input_modality": self.input_modality_resolver(resolved_mode),
                    "note_identity_version": self.source_normalization_version,
                }
            ),
        )


def locomo_input_modality(mode: str) -> str:
    if mode == "speaker_caption":
        return "caption-augmented-text"
    return "text"


ATANT_PROFILE = BenchmarkIngestionProfile(
    benchmark="atant",
    renderer_factory=lambda mode: DefaultInteractionRenderer(),
    input_modality_resolver=lambda mode: "text",
    source_normalization_version="compact_v0",
    default_rendering_mode="default",
    supported_rendering_modes=("default",),
)

LOCOMO_PROFILE = BenchmarkIngestionProfile(
    benchmark="locomo",
    renderer_factory=LocomoInteractionRenderer,
    input_modality_resolver=locomo_input_modality,
    source_normalization_version="compact_v0",
    default_rendering_mode="speaker_caption",
    supported_rendering_modes=(
        "raw_text",
        "speaker_text",
        "speaker_caption",
    ),
)

LONGMEMEVAL_PROFILE = BenchmarkIngestionProfile(
    benchmark="longmemeval",
    renderer_factory=lambda mode: DefaultInteractionRenderer(),
    input_modality_resolver=lambda mode: "text",
    source_normalization_version=LONGMEMEVAL_MESSAGE_NORMALIZATION_VERSION,
    default_rendering_mode="default",
    supported_rendering_modes=("default",),
)
