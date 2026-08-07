import collections
import math
from dataclasses import dataclass
from typing import FrozenSet, Hashable, Iterable, List, Mapping, Set, Tuple
import networkx as nx

from src.methods.tag_graph.preference import is_preference_tag
from src.methods.tag_graph.util import query_tokens

NodeId = Hashable


def tokenize_tag(tag: str) -> Set[str]:
    """Extract normalized component tokens from a tag path."""
    clean = str(tag).lstrip("#").lower()
    parts = [p for p in clean.replace("/", " ").replace("-", " ").replace("_", " ").split() if p]
    return {p for p in parts if len(p) > 0 and p not in ("system", "n/a", "na")}


def collect_file_nodes(
    kg: nx.MultiDiGraph,
    *,
    preference_only: bool,
) -> Tuple[NodeId, ...]:
    """Collects eligible file nodes preserving graph node identity."""
    files = [
        n for n, data in kg.nodes(data=True)
        if data.get("kind") == "file"
        and (
            not preference_only
            or any(is_preference_tag(tag) for tag in data.get("extra_tags", []))
        )
    ]
    return tuple(files)


def find_topic_of_file(
    kg: nx.MultiDiGraph,
    file_node: NodeId,
) -> NodeId | None:
    """Returns the first incoming topic source for a file node, or None."""
    for source, _, data in kg.in_edges(file_node, data=True):
        if data.get("kind") == "topic-file":
            return source
    return None


def collect_file_topics(
    kg: nx.MultiDiGraph,
    files: Iterable[NodeId],
) -> Mapping[NodeId, NodeId | None]:
    """Precomputes file-to-topic mapping for eligible files."""
    return {fpath: find_topic_of_file(kg, fpath) for fpath in files}


def collect_file_tags(
    kg: nx.MultiDiGraph,
    files: Iterable[NodeId],
) -> Mapping[NodeId, FrozenSet[NodeId]]:
    """Collects direct tags (extra_tags + tag-topic-file) for each eligible file node."""
    file_tags = {}
    for fpath in files:
        direct_tags = set(kg.nodes[fpath].get("extra_tags", []))
        for topic_id, _, d in kg.in_edges(fpath, data=True):
            if d.get("kind") == "topic-file":
                for tag, _, td in kg.in_edges(topic_id, data=True):
                    if td.get("kind") == "tag-topic":
                        direct_tags.add(tag)
        file_tags[fpath] = frozenset(direct_tags)
    return file_tags


@dataclass(frozen=True)
class LexicalStatistics:
    file_contents: Mapping[NodeId, str]
    file_tokens: Mapping[NodeId, FrozenSet[str]]
    document_frequency: Mapping[str, int]
    idf: Mapping[str, float]


def compute_lexical_statistics(
    kg: nx.MultiDiGraph,
    files: Iterable[NodeId],
) -> LexicalStatistics:
    """Computes note-body lexical DF and smoothed IDF."""
    file_list = tuple(files)
    N = len(file_list)

    file_contents = {}
    file_tokens = {}
    df = collections.Counter()

    for fpath in file_list:
        content = kg.nodes[fpath].get("content", "")
        tokens = query_tokens(content)
        file_contents[fpath] = content
        file_tokens[fpath] = frozenset(tokens)
        for t in tokens:
            df[t] += 1

    idf = {}
    for token, count in df.items():
        idf[token] = math.log((N + 1) / (count + 1)) + 1.0

    return LexicalStatistics(
        file_contents=file_contents,
        file_tokens=file_tokens,
        document_frequency=dict(df),
        idf=idf,
    )


@dataclass(frozen=True)
class TagStatistics:
    tag_token_document_frequency: Mapping[str, int]
    token_idf: Mapping[str, float]
    complete_tag_document_frequency: Mapping[NodeId, int]
    tag_idf: Mapping[NodeId, float]
    file_tags: Mapping[NodeId, FrozenSet[NodeId]]


def compute_tag_statistics(
    *,
    files: Iterable[NodeId],
    file_tags: Mapping[NodeId, FrozenSet[NodeId]],
    kg: nx.MultiDiGraph,
    ontology: nx.DiGraph,
) -> TagStatistics:
    """Computes tag-token DF/IDF and complete-tag DF/IDF across files."""
    file_list = tuple(files)
    N = len(file_list)

    token_df = collections.Counter()
    tag_df = collections.Counter()

    for fpath in file_list:
        direct_tags = file_tags.get(fpath, frozenset())
        tokens_in_file = set()
        for t in direct_tags:
            tag_df[t] += 1
            tokens_in_file.update(tokenize_tag(str(t)))

        for tok in tokens_in_file:
            token_df[tok] += 1

    token_idf = {}
    for tok, count in token_df.items():
        token_idf[tok] = math.log((N + 1) / (count + 1)) + 1.0

    tag_idf = {}
    canonical_ontology = {
        str(n) for n, d in ontology.nodes(data=True)
        if d.get("type") != "alias"
    }
    all_tags = canonical_ontology | set(n for n, d in kg.nodes(data=True) if d.get("kind") == "tag")
    for t in all_tags:
        count = tag_df.get(t, 0)
        raw_idf = math.log((N + 1) / (count + 1)) + 1.0
        tag_idf[t] = raw_idf

    return TagStatistics(
        tag_token_document_frequency=dict(token_df),
        token_idf=token_idf,
        complete_tag_document_frequency=dict(tag_df),
        tag_idf=tag_idf,
        file_tags=file_tags,
    )
