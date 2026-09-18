import re

import networkx as nx

from .canonical import normalize_tag

INDENT_SPACE = "    "


def normalize_alias(text: str) -> str:
    """Normalizes an alias string for comparison/deduplication while preserving surface form separately."""
    s = text.strip().lower()
    s = re.sub(r'[\s\-]+', '_', s)
    s = re.sub(r'[^\w_]', '', s)
    s = re.sub(r'_+', '_', s).strip('_')
    return s


def parse_ontology(text: str) -> nx.DiGraph:
    """Parses an ontology defined in an indented bulleted text format into a NetworkX graph."""
    graph = nx.DiGraph()
    stack = []

    alias_prefix_re = re.compile(r'^([ \t]*)-\s*@alias\s+(.+)$')
    alias_postfix_re = re.compile(r'^([ \t]*)-\s*(.+?)\s*@alias\s*$')
    item_re = re.compile(r'^([ \t]*)-\s*(.+)$')

    for line in text.splitlines():
        line_str = line.rstrip()
        # Strip inline comments (e.g. " - caroline #preference")
        line_clean = line_str.split('#')[0].rstrip()
        if not line_clean.strip():
            continue

        indent = len(line_clean) - len(line_clean.lstrip())

        alias_match = alias_prefix_re.match(line_clean)
        if not alias_match:
            alias_match = alias_postfix_re.match(line_clean)

        if alias_match:
            surface_text = alias_match.group(2).strip()
            if not surface_text:
                continue

            while stack and stack[-1][0] >= indent:
                stack.pop()

            if not stack:
                raise ValueError(f"Alias found without parent: '{surface_text}'")

            parent_tag = stack[-1][1]
            norm_alias = normalize_alias(surface_text)
            alias_node_id = f"alias:{parent_tag}:{norm_alias}"

            graph.add_node(
                alias_node_id,
                label=surface_text,
                normalized=norm_alias,
                canonical=parent_tag,
                type="alias",
            )
            graph.add_edge(alias_node_id, parent_tag, relation="alias-of")
        else:
            item_match = item_re.match(line_clean)
            if not item_match:
                continue

            raw_text = item_match.group(2).strip()
            tag = normalize_tag(raw_text)

            while stack and stack[-1][0] >= indent:
                stack.pop()

            parent_tag = stack[-1][1] if stack else ""
            full_tag = f"{parent_tag}/{tag}" if parent_tag else tag

            graph.add_node(full_tag, label=tag, type="canonical")
            if parent_tag:
                graph.add_edge(parent_tag, full_tag, relation="parent-of")

            stack.append((indent, full_tag))

    return graph


def to_markdown(graph: nx.DiGraph) -> str:
    lines = []

    canonical_nodes = [
        node for node, d in graph.nodes(data=True)
        if d.get("type") != "alias"
    ]

    def get_canonical_parents(node):
        return [
            p for p in graph.predecessors(node)
            if graph.nodes[p].get("type") != "alias" and graph.edges[p, node].get("relation") != "alias-of"
        ]

    roots = [node for node in canonical_nodes if not get_canonical_parents(node)]

    def dfs(node: str, depth: int):
        indent = INDENT_SPACE * depth
        label = graph.nodes[node].get("label") or str(node).split("/")[-1]
        lines.append(f"{indent}- {label}")

        alias_preds = [
            p for p in graph.predecessors(node)
            if graph.edges[p, node].get("relation") == "alias-of" or graph.nodes[p].get("type") == "alias"
        ]
        alias_nodes = sorted(
            alias_preds,
            key=lambda a: (graph.nodes[a].get("label", "").lower(), graph.nodes[a].get("label", ""))
        )
        alias_indent = INDENT_SPACE * (depth + 1)
        for a_node in alias_nodes:
            a_label = graph.nodes[a_node].get("label", "")
            lines.append(f"{alias_indent}- @alias {a_label}")

        canonical_children = [
            c for c in graph.successors(node)
            if graph.nodes[c].get("type") != "alias" and graph.edges[node, c].get("relation") != "alias-of"
        ]
        for child in sorted(canonical_children, key=lambda x: str(x)):
            dfs(child, depth + 1)

    for root in sorted(roots, key=lambda x: str(x)):
        dfs(root, 0)

    return "\n".join(lines)

