from dataclasses import dataclass
from types import MappingProxyType
from typing import FrozenSet, Hashable, Mapping, Tuple
import networkx as nx

from .corpus_stats import (
    NodeId,
    collect_file_nodes,
    collect_file_tags,
    collect_file_topics,
    compute_lexical_statistics,
    compute_tag_statistics,
)


@dataclass(frozen=True)
class CorpusView:
    files: Tuple[NodeId, ...]
    file_contents: Mapping[NodeId, str]
    file_tokens: Mapping[NodeId, FrozenSet[str]]
    file_tags: Mapping[NodeId, FrozenSet[NodeId]]

    lexical_document_frequency: Mapping[str, int]
    lexical_idf: Mapping[str, float]

    tag_token_document_frequency: Mapping[str, int]
    token_idf: Mapping[str, float]

    complete_tag_document_frequency: Mapping[NodeId, int]
    tag_idf: Mapping[NodeId, float]

    @property
    def document_count(self) -> int:
        return len(self.files)


def build_corpus_view(
    kg: nx.MultiDiGraph,
    ontology: nx.DiGraph,
    *,
    preference_only: bool,
) -> CorpusView:
    """Builds an immutable CorpusView for standard or preference-only files."""
    files = collect_file_nodes(kg, preference_only=preference_only)
    file_tags = collect_file_tags(kg, files)
    lex_stats = compute_lexical_statistics(kg, files)
    tag_stats = compute_tag_statistics(
        files=files,
        file_tags=file_tags,
        kg=kg,
        ontology=ontology,
    )

    return CorpusView(
        files=files,
        file_contents=MappingProxyType(dict(lex_stats.file_contents)),
        file_tokens=MappingProxyType(dict(lex_stats.file_tokens)),
        file_tags=MappingProxyType(dict(file_tags)),
        lexical_document_frequency=MappingProxyType(dict(lex_stats.document_frequency)),
        lexical_idf=MappingProxyType(dict(lex_stats.idf)),
        tag_token_document_frequency=MappingProxyType(dict(tag_stats.tag_token_document_frequency)),
        token_idf=MappingProxyType(dict(tag_stats.token_idf)),
        complete_tag_document_frequency=MappingProxyType(dict(tag_stats.complete_tag_document_frequency)),
        tag_idf=MappingProxyType(dict(tag_stats.tag_idf)),
    )


@dataclass(frozen=True)
class RetrievalContext:
    knowledge_graph: nx.MultiDiGraph
    ontology_graph: nx.DiGraph

    all_notes: CorpusView
    preference_notes: CorpusView

    tag_pool: Tuple[NodeId, ...]
    topic_by_file: Mapping[NodeId, NodeId | None]

    def corpus(self, *, preference_only: bool) -> CorpusView:
        return self.preference_notes if preference_only else self.all_notes


def build_retrieval_context(
    kg: nx.MultiDiGraph,
    ontology: nx.DiGraph,
) -> RetrievalContext:
    """Constructs a complete reusable RetrievalContext."""
    raw_pool = set(str(node) for node in ontology.nodes) | {
        node for node, data in kg.nodes(data=True) if data.get("kind") == "tag"
    }
    tag_pool = tuple(raw_pool)

    all_files = collect_file_nodes(kg, preference_only=False)
    topic_map = collect_file_topics(kg, all_files)

    all_notes = build_corpus_view(kg, ontology, preference_only=False)
    preference_notes = build_corpus_view(kg, ontology, preference_only=True)

    return RetrievalContext(
        knowledge_graph=kg,
        ontology_graph=ontology,
        all_notes=all_notes,
        preference_notes=preference_notes,
        tag_pool=tag_pool,
        topic_by_file=MappingProxyType(dict(topic_map)),
    )
