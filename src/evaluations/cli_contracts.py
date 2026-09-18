from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from src.benchmarks.selection import CaseSelection


@dataclass(frozen=True)
class EvaluationOptions:
    benchmark: str
    dataset_path: Path
    preextracted_root: Path
    output_csv: Path
    output_json: Optional[Path]
    split: Optional[str]
    selection: CaseSelection
    query_limit: Optional[int]
    question_type: Optional[str]
    method: str
    retrieval_depth: Optional[int]
    result_limit: Optional[int]
    answer_context_limit: Optional[int]
    retrieval_only: bool
    ingestion_mode: Optional[str]
    rendering_mode: Optional[str] = None
    note_identity_version: Optional[str] = None
    retrieval_mode: str = "baseline"
    debug_diagnostics: bool = False
