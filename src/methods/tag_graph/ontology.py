import re

import networkx as nx

from .canonical import normalize_tag

INDENT_SPACE = "    "


def parse_ontology(text: str) -> nx.DiGraph:
    """Parses an ontology defined in an indented, bulleted text format into a NetworkX graph."""
    graph = nx.DiGraph()
    stack = []

    regex = re.compile(r'^([ \t]*)-\s*(?:(@alias)\s+)?([\w.-]+)')

    for line in text.splitlines():
        match = regex.match(line)
        if not match:
            continue

        indent = len(match.group(1).expandtabs(4))
        is_alias = match.group(2) is not None
        tag = normalize_tag(match.group(3).strip())

        while stack and stack[-1][0] >= indent:
            stack.pop()

        parent_tag = stack[-1][1] if stack else ""

        if is_alias:
            if parent_tag:
                full_tag = f"{parent_tag}/{tag}"
                graph.add_node(full_tag, label=tag, type="alias")
                graph.add_edge(full_tag, parent_tag, relation="alias-of")
            else:
                raise ValueError(f"Alias found without parent: {tag}")
        else:
            full_tag = f"{parent_tag}/{tag}" if parent_tag else tag

            graph.add_node(full_tag, label=tag, type="canonical")
            if parent_tag:
                graph.add_edge(parent_tag, full_tag, relation="parent-of")

            stack.append((indent, full_tag))

    return graph


def to_markdown(graph: nx.DiGraph) -> str:
    lines = []
    roots = [node for node, indegree in graph.in_degree() if indegree == 0]

    def dfs(node, depth):
        indent = INDENT_SPACE * depth

        node_data = graph.nodes.get(node, {})
        is_alias = node_data.get("type") == "alias"
        label = node.split("/")[-1]

        if is_alias:
            lines.append(f"{indent}- {label} @alias")
        else:
            lines.append(f"{indent}- {label}")
            children = list(graph.successors(node))

            for child in sorted(children, key=str):
                dfs(child, depth + 1)

    for root in sorted(roots):
        dfs(root, 0)

    return "\n".join(lines)
