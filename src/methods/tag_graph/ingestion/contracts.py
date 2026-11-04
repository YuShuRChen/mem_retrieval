from dataclasses import dataclass, field
from typing import Any, List, Dict, Mapping, Tuple

FOUR_PASS_PIPELINE_VERSION = "four_pass_hierarchical_v6"


@dataclass(frozen=True)
class TurnInput:
    user_text: str
    assistant_text: str
    history_context: str
    evidence_source_format: str = "plain"


@dataclass(frozen=True)
class StageStatus:
    user_concepts: str
    assistant_concepts: str
    mapping: str
    pruning: str


@dataclass(frozen=True)
class TurnIngestionResult:
    user_concepts: List[dict]
    assistant_concepts: List[dict]
    candidates: List[dict]
    mappings: List[dict]
    proposed_mappings: List[dict]
    tags: Dict[str, List[str]]
    stage_status: StageStatus
    metrics: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    aliases: Dict[str, List[str]] = field(default_factory=dict)
    has_memory_worthy_content: bool = True

    user_structured_facts: Tuple[Any, ...] = ()
    assistant_structured_facts: Tuple[Any, ...] = ()
    deterministic_candidates: Tuple[Dict[str, Any], ...] = ()
    deterministic_fact_map: Mapping[str, Any] = field(default_factory=dict)
    candidate_provenance: Mapping[str, Any] = field(default_factory=dict)
    merge_diagnostics: Tuple[Any, ...] = ()
    structured_preservation_diagnostics: Tuple[Any, ...] = ()
    structured_fact_gate_diagnostics: Tuple[Any, ...] = ()
