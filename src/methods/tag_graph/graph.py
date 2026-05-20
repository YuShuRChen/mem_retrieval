from collections import defaultdict
from datetime import date
from pathlib import Path
from typing import Any, Dict, List, Tuple

import networkx as nx

from src.methods.base import Base

from .canonical import get_topic_id, normalize_tag, CATEGORIES
from .models import Note, FiveWs, RetrievalHit
from .notes import parse_note, to_filename, to_note
from .ontology import parse_ontology, to_markdown
from .prompts import format_response


class TagGraph(Base):
    def __init__(self, storage_dir: Path, filename_len=150, llm=None):
        super().__init__(storage_dir, llm)
        self.filename_len = filename_len
        self.engine = GraphEngine()
        self._refresh_engine()

    def _refresh_engine(self):
        all_files = self._load_storage("**/*.md")

        ontology = None
        notes = []

        if not all_files:
            print("No files found. Creating an empty ontology.")
            self._write_note("ontology.md", "")
            ontology = ""
        else:
            for f in all_files:
                filename = Path(f["path"]).name
                if filename == "ontology.md":
                    ontology = f["content"]
                else:
                    notes.append(parse_note(f))

        if ontology is not None:
            self.engine.build(notes, ontology)
        else:
            raise FileNotFoundError(f"Ontology file not found")

    def remember(self, fields: Dict[str, Any]):
        prompt = fields.get("prompt")
        response = fields.get("response")
        field_date = fields.get("file_date")
        assert isinstance(prompt, str)
        assert isinstance(response, str)
        assert isinstance(field_date, date)

        all_tags = self.engine.ontology.get_all_tags()
        tags, content = format_response(response)

        fws = {cat: [] for cat in CATEGORIES}
        has_new_tag = False
        for cat, tag in tags:
            if tag not in all_tags:
                tag, is_new = self.engine.ontology.add_tag(tag)
                if is_new:
                    has_new_tag = True
                    all_tags = self.engine.ontology.get_all_tags()
            if cat in CATEGORIES:
                fws[cat].append(tag)

        if has_new_tag:
            self._write_note("ontology.md", self.engine.ontology.to_markdown())

        fws = FiveWs(**fws)

        self._write_note(to_filename(field_date, fws, self.filename_len), to_note(tags, f"{prompt}\n{content}"))
        self._refresh_engine()

    def query(self, text: str) -> List[Dict[str, str]]:
        # TODO: Implement retrieval
        hit = self.engine.search(text, k=5)
        return [{"role": "system", "content": "Instructions..."}, {"role": "user", "content": "Context + Question"}]


class GraphEngine:
    def __init__(self):
        self.kg = nx.MultiDiGraph()
        self.ontology = OntologyGraph()

    def build(self, notes: List[Note], ontology: str):
        self.ontology.parse(ontology)
        self.kg.clear()

        topics_map = {}

        for note in notes:
            ws, extra, conflicts = self._extract_semantics(note.tags)
            note.five_ws = ws
            note.extra_tags = extra
            topic_key = ws.to_key()
            if topic_key not in topics_map:
                tid = get_topic_id(ws)
                topics_map[topic_key] = tid
                self.kg.add_node(tid, kind="topic", **ws.to_dict())

            topic_id = topics_map[topic_key]

            self.kg.add_node(note.path, kind="file", content=note.content, date=note.date)
            self.kg.add_edge(topic_id, note.path, kind="topic-file")

            for cat, raw_tag in note.tags:
                tag = normalize_tag(raw_tag)
                self.kg.add_node(tag, kind="tag")
                self.kg.add_edge(tag, topic_id, kind="tag-topic")

        self.link_similar_topics()

    def _extract_semantics(self, tags: List[Tuple[str, str]]) -> Tuple[FiveWs, List[str], List[str]]:
        ws_data = defaultdict(list)
        extra_tags, conflicts = [], []

        for cat, raw_tag in tags:
            tag = normalize_tag(raw_tag)
            qualified = f"{cat}/{tag}" if cat in CATEGORIES else tag
            canonical_options = self.ontology.resolve(qualified)
            if len(canonical_options) > 1:
                conflicts.append(f"Ambiguity: {qualified} could be {', '.join(canonical_options)}")
            resolved_tag = canonical_options[0]
            if cat in CATEGORIES:
                prefix = f"{cat}/"
                value = resolved_tag[len(prefix):] if resolved_tag.startswith(prefix) else resolved_tag
                ws_data[cat].append(value)
            else:
                extra_tags.append(resolved_tag)
        final_ws = {}
        for w in CATEGORIES:
            if w == "who":
                p = set(ws_data[w])
                p.add("Me")
                final_ws[w] = sorted(list(p))
            else:
                final_ws[w] = sorted(list(set(ws_data[w]))) if ws_data[w] else ["n/a"]
        return FiveWs(**final_ws), extra_tags, conflicts

    def search(self, query: str, k: int) -> List[RetrievalHit]:
        from .retrieval import retrieve
        return retrieve(self.kg, query, self.ontology, k)

    # def get_files_by_tag(self, tag: str) -> List[str]:
    #     pass
    # if tag not in self.kg: return []
    # files = set()
    # for neighbor in self.kg.successors(tag):
    #     edge_data = self.kg.get_edge_data(tag, neighbor)
    #     if any(d.get("kind") == "tag-topic" for d in edge_data.values()):
    #         for file_node in self.kg.successors(neighbor):
    #             f_edge = self.kg.get_edge_data(neighbor, file_node)
    #             if any(d.get("kind") == "topic-file" for d in f_edge.values()):
    #                 files.add(file_node)
    # return list(files)

    def link_similar_topics(self, threshold: int = 3):
        topics = [n for n, d in self.kg.nodes(data=True) if d.get("kind") == "topic"]
        for i, t1 in enumerate(topics):
            for t2 in topics[i + 1:]:
                matches = 0
                shared_info = []
                for w in ["who", "what", "where", "why"]:
                    v1 = set(self.kg.nodes[t1].get(w, ["n/a"]))
                    v2 = set(self.kg.nodes[t2].get(w, ["n/a"]))
                    if v1 == {"n/a"} or v2 == {"n/a"}:
                        continue
                    common = v1 & v2
                    if common:
                        matches += 1
                        shared_info.append(f"{w} ({', '.join(common)})")
                if matches >= threshold:
                    self.kg.add_edge(t1, t2, kind="similarity", score=matches, shared=shared_info)


class OntologyGraph:
    def __init__(self):
        self.graph = nx.DiGraph()

    def parse(self, content: str):
        self.graph = parse_ontology(content)

    def add_tag(self, tag: str) -> Tuple[str, bool]:
        normalized = normalize_tag(tag)
        if normalized in self.graph:
            return normalized, False
        self.graph.add_node(normalized)
        return normalized, True

    def resolve(self, tag: str) -> List[str]:
        if tag not in self.graph:
            return [tag]
        canonicals = [str(v) for u, v, d in self.graph.out_edges(tag, data=True) if d.get("relation") == "alias-of"]
        return canonicals if canonicals else [tag]

    def get_related_tags_with_distances(self, tag: str, max_dist: int = 2) -> Dict[str, int]:
        if tag not in self.graph:
            return {tag: 0}
        undirected = self.graph.to_undirected()
        return nx.single_source_shortest_path_length(undirected, tag, cutoff=max_dist)

    def get_all_tags(self) -> List[str]:
        return list(str(n) for n in self.graph.nodes)

    def to_markdown(self) -> str:
        return to_markdown(self.graph)
