import json
from datetime import date


# Helper to handle date serialization in JSON
class GraphEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, date):
            return obj.isoformat()
        return super().default(obj)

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
