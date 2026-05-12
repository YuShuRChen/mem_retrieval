import networkx as nx
import json
import re

from collections import defaultdict
from datetime import date
from pathlib import Path
from typing import List, Dict, Tuple

from src.methods.base import Base
from src.methods.models import RetrievalHit
from src.methods.tag_graph.models import Note, FiveWs
from canonical import topic_id as canonical_topic_id, CATEGORIES, canonical_value


class TagGraph(Base):
    def __init__(self, storage_dir: Path):
        super().__init__(storage_dir)
        self.engine = GraphEngine()
        self._refresh_engine()

    def _refresh_engine(self):
        all_files = self._load_storage("**/*.md")
        ontology_path = self.storage_dir / "ontology.md"
        if not ontology_path.exists():
            if len(all_files) == 0:
                self._write_note("ontology.md", "")
            else:
                raise FileNotFoundError(f"Ontology file not found: {ontology_path}")
        ontology = ontology_path.read_text(encoding="utf-8")
        notes = []
        for f in all_files:
            if f["path"] == "ontology.md": continue
            notes.append(self._parse_raw_to_note(f))
        self.engine.build(notes, ontology)

    @staticmethod
    def _parse_raw_to_note(raw: dict) -> Note:
        content = raw["content"]
        lines = content.splitlines()

        tags = re.findall(r'#[\w/-]+', lines[0])
        body = "\n".join(lines[1:]).strip()

        return Note(
            path=raw["path"],
            content=body,
            tags=tags,
        )

    def remember(self, raw_text: str, metadata: dict = None):
        pass

    def query(self, question: str, threshold=0.7, k=5) -> List[RetrievalHit]:
        pass


class GraphEngine:
    def __init__(self):
        self.kg = nx.MultiDiGraph()
        self.ontology = OntologyGraph()

    def build(self, notes: List[Note], ontology: str):
        # GraphEngine wipes its memory and runs.build(notes).
        #     * It creates a node for every file.
        #     * It creates a node for every tag.
        #     * It asks OntologyGraph: "Is this tag related to any others?"
        #     * It draws lines(edges) between them all.
        self.ontology.parse(ontology)
        self.kg.clear()
        self.kg = self.build_knowledge_graph(self.ontology)

    def get_files_by_tag(self, tag: str) -> List[str]:
        if tag not in self.kg: return []
        files = set()
        for neighbor in self.kg.successors(tag):
            edge_data = self.kg.get_edge_data(tag, neighbor)
            if any(d.get("kind") == "tag-topic" for d in edge_data.values()):
                for file_node in self.kg.successors(neighbor):
                    f_edge = self.kg.get_edge_data(neighbor, file_node)
                    if any(d.get("kind") == "topic-file" for d in f_edge.values()):
                        files.add(file_node)
        return list(files)

    def link_similar_topics(kg: nx.MultiDiGraph, threshold: int = 3):
        topics = [n for n, d in kg.nodes(data=True) if d.get("kind") == "topic"]
        categories = ["who", "what", "where", "why"]
        for i, t1 in enumerate(topics):
            for t2 in topics[i + 1:]:
                matches = 0
                shared_info = []
                for w in categories:
                    v1 = set(kg.nodes[t1].get(w, ("n/a",)))
                    v2 = set(kg.nodes[t2].get(w, ("n/a",)))
                    if v1 == {"n/a"} or v2 == {"n/a"}: continue
                    common = v1 & v2
                    if common:
                        matches += 1
                        shared_info.append(f"{w} ({', '.join(common)})")
                if matches >= threshold:
                    kg.add_edge(t1, t2, kind="similarity", score=matches, shared=shared_info)

    def build_knowledge_graph(self, notes: list[Note], ontology: OntologyGraph) -> nx.MultiDiGraph:
        kg = nx.MultiDiGraph()
        topics_map = {}
        topic_ws_accumulator = defaultdict(lambda: defaultdict(set))
        topic_extra_tags = defaultdict(set)
        topic_conflicts = defaultdict(set)
        for note in notes:
            ws, extra, conflicts = extract_metadata(note.tags, ontology)
            topic_key = ws.to_topic_key()
            if topic_key not in topics_map:
                tid = canonical_topic_id(ws)
                topics_map[topic_key] = tid
                kg.add_node(tid, kind="topic")
            topic_id = topics_map[topic_key]
            for w in ["who", "what", "when", "where", "why"]:
                vals = getattr(ws, w)
                if vals != ("n/a",):
                    topic_ws_accumulator[topic_id][w].update(vals)
            topic_extra_tags[topic_id].update(extra)
            topic_conflicts[topic_id].update(conflicts)
            kg.add_node(note.path, kind="file", date=note.date, content=note.content, extra_tags=extra)
            kg.add_edge(topic_id, note.path, kind="topic-file")
            for raw_tag in note.tags:
                tag = _canonicalize_tag(raw_tag)
                kg.add_node(tag, kind="tag")
                kg.add_edge(tag, topic_id, kind="tag-topic")
        for topic_id in topic_ws_accumulator:
            for w, values in topic_ws_accumulator[topic_id].items():
                kg.nodes[topic_id][w] = tuple(sorted(values))
            kg.nodes[topic_id]["extra_tags"] = list(topic_extra_tags[topic_id])
            kg.nodes[topic_id]["conflicts"] = list(topic_conflicts[topic_id])
        self.link_similar_topics(kg)
        return kg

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


class OntologyGraph:
    def __init__(self):
        self.graph = nx.DiGraph()

    def parse(self, content: str):
        self.graph.clear()
        lines = content.splitlines()
        stack = []
        for line in lines:
            match = re.match(r'^(\s*)-\s*(#[\w/-]+|@alias\s+#[\w/-]+)', line)
            if not match: continue
            indent = len(match.group(1))
            raw_text = match.group(2)
            while stack and stack[-1][0] >= indent:
                stack.pop()
            if raw_text.startswith("@alias"):
                alias_tag = _canonicalize_tag(raw_text.replace("@alias", "").strip())
                if stack:
                    canonical_tag = stack[-1][1]
                    self.graph.add_node(alias_tag)
                    self.graph.add_node(canonical_tag)
                    self.graph.add_edge(alias_tag, canonical_tag, relation="alias-of")
            else:
                tag = _canonicalize_tag(raw_text)
                self.graph.add_node(tag)
                if stack:
                    self.graph.add_edge(stack[-1][1], tag, relation="parent-of")
                stack.append((indent, tag))

    def resolve(self, tag: str) -> List[str]:
        if tag not in self.graph: return [tag]
        canonicals = [v for u, v, d in self.graph.out_edges(tag, data=True) if d.get("relation") == "alias-of"]
        return canonicals if canonicals else [tag]

    def get_related_tags_with_distances(self, tag: str, max_dist: int = 2) -> Dict[str, int]:
        if tag not in self.graph: return {tag: 0}
        undirected = self.graph.to_undirected()
        return nx.single_source_shortest_path_length(undirected, tag, cutoff=max_dist)

    def get_all_tags(self) -> list[str]:
        return list(self.graph.nodes)


def _canonicalize_tag(tag: str) -> str:
    body = tag.lstrip("#")
    if "/" not in body:
        return tag
    cat, _, val = body.partition("/")
    if cat not in CATEGORIES:
        return tag
    cv = canonical_value(val)
    return f"#{cat}/{cv}" if cv else tag


# Helper to handle date serialization in JSON
class GraphEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, date):
            return obj.isoformat()
        return super().default(obj)


def extract_metadata(tags: List[str], ontology: OntologyGraph) -> Tuple[FiveWs, List[str], List[str]]:
    ws_data = defaultdict(list)
    extra_tags = []
    conflicts = []
    core_prefixes = ["who", "what", "when", "where", "why"]
    for raw_tag in tags:
        tag = _canonicalize_tag(raw_tag)
        canonical_options = ontology.resolve(tag)
        if len(canonical_options) > 1:
            conflicts.append(f"Ambiguity: {tag} could be {', '.join(canonical_options)}")
        resolved_tag = canonical_options[0]
        matched = False
        for w in core_prefixes:
            prefix = f"#{w}/"
            if resolved_tag.startswith(prefix):
                ws_data[w].append(resolved_tag[len(prefix):])
                matched = True
                break
        if not matched:
            extra_tags.append(resolved_tag)
    final_ws = {}
    for w in core_prefixes:
        if w == "who":
            p = set(ws_data[w])
            p.add("Me")
            final_ws[w] = tuple(sorted(p))
        else:
            final_ws[w] = tuple(sorted(set(ws_data[w]))) if ws_data[w] else ("n/a",)
    return FiveWs(**final_ws), extra_tags, conflicts
