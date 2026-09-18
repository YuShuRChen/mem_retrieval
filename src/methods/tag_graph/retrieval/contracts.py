from dataclasses import dataclass, field
from typing import FrozenSet, Hashable, Mapping, Sequence, Tuple

NodeId = Hashable


@dataclass(frozen=True)
class QueryTagCandidate:
    tag: NodeId
    match_score: float
    matched_tokens: Tuple[str, ...]
    token_idf_contributions: Mapping[str, float]
    branch: str
    match_source: str = "canonical"
    matched_text: str = ""
    semantic_support: bool = True
    numeric_match_used: bool = False


@dataclass(frozen=True)
class SelectedQueryTag:
    tag: NodeId
    weight: float
    match_score: float
    matched_tokens: Tuple[str, ...]
    token_idf_contributions: Mapping[str, float]
    branch: str
    match_source: str = "canonical"
    matched_text: str = ""
    semantic_support: bool = True
    numeric_match_used: bool = False


@dataclass(frozen=True)
class QueryTagSelection:
    candidates: Tuple[QueryTagCandidate, ...]
    selected: Tuple[SelectedQueryTag, ...]


@dataclass(frozen=True)
class ExpandedTag:
    query_tag: NodeId
    resolved_tag: NodeId
    relationship: str
    distance: int
    relationship_weight: float
    branch: str


@dataclass(frozen=True)
class TagContribution:
    file_node: NodeId
    query_tag: NodeId
    matched_tag: NodeId
    branch: str

    query_weight: float
    tag_idf: float
    relationship: str
    relationship_weight: float
    raw_score: float

    removed_as_redundant: bool = False


@dataclass(frozen=True)
class TagScoreResult:
    tag_scores_by_file: Mapping[NodeId, float]
    direct_contrib_by_file: Mapping[NodeId, float]
    ancestor_contrib_by_file: Mapping[NodeId, float]
    descendant_contrib_by_file: Mapping[NodeId, float]
    sibling_contrib_by_file: Mapping[NodeId, float]
    matched_tags_by_file: Mapping[NodeId, Tuple[str, ...]]
    expansion_tags_by_file: Mapping[NodeId, Tuple[str, ...]]
    reasons_by_file: Mapping[NodeId, Tuple[str, ...]]
    branches_used_by_file: Mapping[NodeId, Tuple[str, ...]]
    redundant_removed_by_file: Mapping[NodeId, bool]
    suggestions_by_file: Mapping[NodeId, Tuple[str, ...]]
