from typing import Dict, List, Set, Tuple
import networkx as nx

from .contracts import ExpandedTag, SelectedQueryTag, NodeId


def resolve_node_path(tag: str, ontology: nx.DiGraph) -> str:
    """Resolves leaf/suffix tag string to canonical ontology node path."""
    if ontology.has_node(tag):
        return tag
    clean = str(tag).lstrip("#")
    if ontology.has_node(clean):
        return clean
    matches = [str(n) for n in ontology.nodes if str(n).endswith(f"/{clean}") or str(n) == clean]
    if len(matches) == 1:
        return matches[0]
    leaf = clean.split("/")[-1]
    matches = [str(n) for n in ontology.nodes if str(n).endswith(f"/{leaf}") or str(n) == leaf]
    if len(matches) == 1:
        return matches[0]
    return clean


def get_tag_branch(tag: str, ontology: nx.DiGraph) -> str:
    """Determines top-level ontology/category branch for a tag."""
    clean = str(tag).lstrip("#")
    parts = clean.split("/")
    if len(parts) > 1 and parts[0]:
        return parts[0]
    if tag in ontology:
        ancestors = [n for n in nx.ancestors(ontology, tag) if ontology.in_degree(n) == 0 or len(n.split("/")) == 1]
        if ancestors:
            return ancestors[0]
    return str(tag)


def get_directional_relationship(q_tag: str, target_tag: str, ontology: nx.DiGraph) -> str:
    """Determines directional relationship of target_tag relative to query tag q_tag."""
    if target_tag == q_tag:
        return "direct"

    q_node = resolve_node_path(q_tag, ontology)
    t_node = resolve_node_path(target_tag, ontology)

    if q_node == t_node:
        return "direct"

    if ontology.has_node(q_node) and ontology.has_node(t_node):
        if t_node in nx.descendants(ontology, q_node):
            return "descendant"
        if t_node in nx.ancestors(ontology, q_node):
            return "ancestor"
        q_parents = set(ontology.predecessors(q_node))
        t_parents = set(ontology.predecessors(t_node))
        if q_parents and (q_parents & t_parents):
            return "sibling"

    q_clean = q_node.lstrip("#")
    t_clean = t_node.lstrip("#")

    if t_clean.startswith(q_clean + "/"):
        return "descendant"
    if q_clean.startswith(t_clean + "/"):
        return "ancestor"

    q_parts = q_clean.split("/")
    t_parts = t_clean.split("/")
    if len(q_parts) > 1 and len(t_parts) > 1 and q_parts[:-1] == t_parts[:-1] and q_parts[-1] != t_parts[-1]:
        return "sibling"

    return "unrelated"


def classify_relationship(query_tag: NodeId, related_tag: NodeId, ontology: nx.DiGraph) -> str:
    return get_directional_relationship(str(query_tag), str(related_tag), ontology)


def get_related_tags_with_distances(ontology: nx.DiGraph, root_tag: str, max_dist: int = 2) -> Dict[str, int]:
    """Retrieve related tags within max_dist using BFS (horizontal & vertical)."""
    visited = {root_tag: 0}
    queue = [root_tag]

    while queue:
        curr = queue.pop(0)
        curr_dist = visited[curr]
        if curr_dist >= max_dist:
            continue

        neighbors = list(ontology.successors(curr)) + list(ontology.predecessors(curr))
        for n in neighbors:
            if "system/" in n.lower():
                continue
            if n not in visited:
                visited[n] = curr_dist + 1
                queue.append(n)

    return visited


def expand_query_tag(
    *,
    query_tag: SelectedQueryTag,
    ontology: nx.DiGraph,
    max_depth: int = 2,
    enable_siblings: bool = True,
    relationship_weights: Dict[str, float],
) -> Tuple[ExpandedTag, ...]:
    """Expands a single selected query tag through the ontology."""
    related_map = get_related_tags_with_distances(ontology, str(query_tag.tag), max_dist=max_depth)
    expanded = []

    for tag, dist in related_map.items():
        rel = get_directional_relationship(str(query_tag.tag), tag, ontology)
        if rel == "sibling" and not enable_siblings:
            continue
        rel_w = relationship_weights.get(rel, 1.0 / (dist + 1))
        expanded.append(
            ExpandedTag(
                query_tag=query_tag.tag,
                resolved_tag=tag,
                relationship=rel,
                distance=dist,
                relationship_weight=rel_w,
                branch=query_tag.branch,
            )
        )

    return tuple(expanded)
