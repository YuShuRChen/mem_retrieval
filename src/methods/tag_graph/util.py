import json
import re
from datetime import date
from typing import List, Set


# Helper to handle date serialization in JSON
class GraphEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, date):
            return obj.isoformat()
        return super().default(obj)


def query_tokens(query: str) -> Set[str]:
    """Tokenize and normalize text to alphanumeric words."""
    tokens = {re.sub(r"\W+", "", w) for w in query.lower().split()}
    return {t for t in tokens if t and (len(t) > 2 or t.isdigit() or len(t) == 1)}


def query_token_list(text: str) -> List[str]:
    """Same normalization as `query_tokens`, but keeps duplicates and order (BM25 needs term frequency)."""
    tokens = (re.sub(r"\W+", "", w) for w in text.lower().split())
    return [t for t in tokens if t and (len(t) > 2 or t.isdigit() or len(t) == 1)]


def tag_leaf_tokens(tag: str) -> Set[str]:
    """`#what/Glass_Menagerie` → {'glass', 'menagerie', 'glass menagerie'}."""
    leaf = tag.split("/")[-1].lstrip("#").lower()
    phrase = leaf.replace("_", " ").replace("-", " ").strip()
    parts = {p for p in re.split(r"\s+", phrase) if p and (len(p) > 2 or p.isdigit() or len(p) == 1)}
    if " " in phrase:
        parts.add(phrase)
    return parts

# def load_from_json(self, file_path: str):
#     with open(file_path, 'r') as f:
#         data = json.load(f)
#     self.kg = nx.MultiDiGraph()
#     for node in data["nodes"]:
#         attrs = node["attributes"]
#         if "date" in attrs and attrs["date"]:
#             attrs["date"] = date.fromisoformat(attrs["date"])
#         self.kg.add_node(node["id"], **attrs)
#     for edge in data["edges"]:
#         self.kg.add_edge(edge["source"], edge["target"], **edge["attributes"])
#
# def save_to_json(self, file_path: str):
#     data = {"nodes": [], "edges": []}
#     for n, d in self.kg.nodes(data=True):
#         data["nodes"].append({"id": n, "attributes": d})
#     for u, v, d in self.kg.edges(data=True):
#         data["edges"].append({"source": u, "target": v, "attributes": d})
#     with open(file_path, 'w') as f:
#         json.dump(data, f, indent=2, cls=GraphEncoder)
