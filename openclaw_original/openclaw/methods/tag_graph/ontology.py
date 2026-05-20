import re
from typing import Dict, List

import networkx as nx

from .canonical import normalize_tag


def parse_ontology(text: str) -> nx.DiGraph:
    graph = nx.DiGraph()
    stack = []

    for line in text.splitlines():
        match = re.match(r'^(\s*)-\s*(#[\w/-]+|@alias\s+#[\w/-]+)', line)
        if not match:
            continue
        indent = len(match.group(1))
        raw_text = match.group(2)
        while stack and stack[-1][0] >= indent:
            stack.pop()

        if raw_text.startswith("@alias"):
            alias_tag = normalize_tag(raw_text.replace("@alias", "").strip())
            if stack:
                canonical_tag = stack[-1][1]
                graph.add_edge(alias_tag, canonical_tag, relation="alias-of")
        else:
            tag = normalize_tag(raw_text)
            graph.add_node(tag)
            if stack:
                graph.add_edge(stack[-1][1], tag, relation="parent-of")
            stack.append((indent, tag))

    return graph
