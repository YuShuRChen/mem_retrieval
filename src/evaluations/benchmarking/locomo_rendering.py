from typing import Any, Mapping, Optional

from src.evaluations.benchmarking.contracts import BenchmarkInteraction
from src.evaluations.benchmarking.interaction_rendering import RenderedInteraction


class LocomoInteractionRenderer:
    name = "locomo"

    def __init__(self, *, mode: str = "speaker_caption"):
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

        # Construct rendered prompt user text, history, and conversation note
        if self.mode == "raw_text":
            if not text and blip:
                prompt_user_text = "[Image shared without textual description]"
                history_entry = "[Image shared without textual description]"
                conversation_text = "### User\n[Image shared without textual description]"
            else:
                prompt_user_text = text
                history_entry = text
                conversation_text = f"### User\n{text}"
        elif self.mode == "speaker_text":
            if text:
                prompt_user_text = f"{speaker}: {text}"
                history_entry = f"{speaker}: {text}"
                conversation_text = f"## {speaker}\n\n{text}"
            elif blip:
                prompt_user_text = f"{speaker} shared an image."
                history_entry = f"{speaker} shared an image."
                conversation_text = f"## {speaker}\n\n{speaker} shared an image."
            else:
                prompt_user_text = ""
                history_entry = ""
                conversation_text = ""
        else:  # speaker_caption
            if text and blip:
                prompt_user_text = f"{speaker}: {text}\n\nAssociated image caption: {blip}"
                history_entry = f"{speaker}: {text}\n\nAssociated image caption: {blip}"
                conversation_text = f"## {speaker}\n\n{text}\n\n**Associated image caption:** {blip}"
            elif blip:  # caption present, text absent -> caption-only memory
                prompt_user_text = f"{speaker} shared an image.\n\nAssociated image caption: {blip}"
                history_entry = f"{speaker} shared an image.\n\nAssociated image caption: {blip}"
                conversation_text = f"## {speaker}\n\n{speaker} shared an image.\n\n**Associated image caption:** {blip}"
            elif text:  # text present, no caption
                prompt_user_text = f"{speaker}: {text}"
                history_entry = f"{speaker}: {text}"
                conversation_text = f"## {speaker}\n\n{text}"
            else:
                prompt_user_text = ""
                history_entry = ""
                conversation_text = ""

        # Stored metadata for provenance
        meta = {
            "renderer": self.name,
            "rendering_mode": self.mode,
            "input_modality": "caption-augmented-text" if (blip and self.mode == "speaker_caption") else "text",
            "has_caption": bool(blip),
            "media_id": media_id,
        }
        if is_missing_speaker:
            meta["missing_speaker"] = True

        return RenderedInteraction(
            prompt_user_text=prompt_user_text,
            prompt_assistant_text="",
            history_entry=history_entry,
            conversation_text=conversation_text,
            metadata=meta
        )
