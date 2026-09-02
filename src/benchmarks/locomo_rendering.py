"""LoCoMo-specific interaction rendering."""

from typing import Any, Mapping, Optional

from src.benchmarks.contracts import BenchmarkInteraction
from src.benchmarks.ingestion_rendering import RenderedInteraction


class LocomoInteractionRenderer:
    name = "locomo"

    def __init__(self, mode: str = "speaker_caption"):
        if mode not in ("raw_text", "speaker_text", "speaker_caption"):
            raise ValueError(f"Invalid LoCoMo rendering mode: {mode}")
        self.mode = mode

    def render(self, interaction: BenchmarkInteraction) -> RenderedInteraction:
        # Use approved fields from interaction metadata only
        raw_speaker = interaction.metadata.get("speaker", "")
        speaker = raw_speaker.strip() if isinstance(raw_speaker, str) else ""
        
        is_missing_speaker = False
        if not speaker:
            speaker = "Unknown speaker"
            is_missing_speaker = True

        blip = interaction.metadata.get("blip_caption", "")
        blip = blip.strip() if isinstance(blip, str) else ""

        media_id = interaction.metadata.get("media_id", "")
        media_id = str(media_id) if media_id is not None else ""

        text = interaction.user_text.strip() if interaction.user_text else ""

        # Construct the rendered prompt user text. TagGraph's own formatting
        # module (methods/tag_graph/ingestion/formatting.py) reconstructs the
        # matching history entry and stored-note Markdown from the metadata
        # normalized below -- keep those three values (speaker/caption/text)
        # in sync with what informs prompt_user_text here.
        if self.mode == "raw_text":
            if not text and blip:
                prompt_user_text = "[Image shared without textual description]"
            else:
                prompt_user_text = text
        elif self.mode == "speaker_text":
            if text:
                prompt_user_text = f"{speaker}: {text}"
            elif blip:
                prompt_user_text = f"{speaker} shared an image."
            else:
                prompt_user_text = ""
        else:  # speaker_caption
            if text and blip:
                prompt_user_text = f"{speaker}: {text}\n\nAssociated image caption: {blip}"
            elif blip:  # caption present, text absent -> caption-only memory
                prompt_user_text = f"{speaker} shared an image.\n\nAssociated image caption: {blip}"
            elif text:  # text present, no caption
                prompt_user_text = f"{speaker}: {text}"
            else:
                prompt_user_text = ""

        # Stored metadata for provenance and TagGraph note-formatting reuse
        meta = {
            "renderer": self.name,
            "rendering_mode": self.mode,
            "input_modality": "caption-augmented-text" if (blip and self.mode == "speaker_caption") else "text",
            "has_caption": bool(blip),
            "media_id": media_id,
            "speaker": speaker,
            "caption": blip,
            "text": text,
        }
        if is_missing_speaker:
            meta["missing_speaker"] = True

        return RenderedInteraction(
            prompt_user_text=prompt_user_text,
            prompt_assistant_text="",
            metadata=meta,
        )
