from collections import defaultdict
from datetime import date
from pathlib import Path
from typing import Dict, List, Tuple

import networkx as nx

from src.methods.base import Base
from src.methods.models import RetrievalHit

from .canonical import (
    CATEGORIES,
    topic_id as canonical_topic_id,
    normalize_category,
    filename_for,
    normalize_tag
)
from .models import Note, FiveWs
from .notes import format_note, parse_note
from .prompts import EXTRACTION_PROMPT


class TagGraph(Base):
    def __init__(self, storage_dir: Path, llm=None):
        super().__init__(storage_dir, llm)
        self.engine = GraphEngine()
        self._refresh_engine()

    def _refresh_engine(self):
        all_files = self._load_storage("**/*.md")

        notes = []
        for f in all_files:
            if f["path"] == "ontology.md":
                continue
            notes.append(parse_note(f))

        ontology_path = self.storage_dir / "ontology.md"
        if not ontology_path.exists():
            if len(all_files) == 0:
                self._write_note("ontology.md", "# Ontology\n")
            else:
                raise FileNotFoundError(f"Ontology file not found: {ontology_path}")

        ontology = ontology_path.read_text(encoding="utf-8")
        self.engine.build(notes, ontology)

    def remember(self, raw_text: str, metadata: dict = None):
        from .prompts import format_extraction_prompt
        current_tags = self.engine.ontology.get_all_tags()
        prompt = format_extraction_prompt(raw_text, current_tags)
        extraction = self.llm.generate_json(prompt)
        fws_dict = {
            cat: normalize_category(cat, extraction.get(cat, "n/a"))
            for cat in CATEGORIES
        }
        fws = FiveWs(**fws_dict)

        all_tags = []
        for cat in CATEGORIES:
            for val in fws_dict[cat]:
                if val.lower() != "n/a":
                    all_tags.append(f"#{cat}/{val}")

        new_note = Note(
            path="",
            content=raw_text,
            tags=all_tags,
            date=date.today()
        )

        fname = filename_for(new_note.date, fws)
        formatted_text = format_note(new_note)
        self._write_note(fname, formatted_text)
        self._refresh_engine()

    def query(self, question: str, threshold=0.7, k=5) -> List[RetrievalHit]:
        return self.engine.search(question, k=k)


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
            topic_key = ws.to_topic_key()
            if topic_key not in topics_map:
                tid = canonical_topic_id(ws)
                topics_map[topic_key] = tid
                # `when` lives on the file node, not the topic — topic_key
                # excludes it, so two notes on different dates can share a
                # topic and we must not let one note's `when` clobber the other.
                topic_attrs = {k: v for k, v in ws.to_dict().items() if k != "when"}
                self.kg.add_node(tid, kind="topic", conflicts=list(conflicts), **topic_attrs)

            topic_id = topics_map[topic_key]

            if conflicts:
                existing = self.kg.nodes[topic_id].get("conflicts", [])
                self.kg.nodes[topic_id]["conflicts"] = list(dict.fromkeys(existing + conflicts))

            self.kg.add_node(
                note.path,
                kind="file",
                content=note.content,
                date=note.date,
                when=list(ws.when),
                extra_tags=list(extra),
            )
            self.kg.add_edge(topic_id, note.path, kind="topic-file")

            for raw_tag in note.tags:
                tag = normalize_tag(raw_tag)
                self.kg.add_node(tag, kind="tag")
                self.kg.add_edge(tag, topic_id, kind="tag-topic")

        self.link_similar_topics()

    def _extract_semantics(self, tags: List[str]) -> Tuple[FiveWs, List[str], List[str]]:
        ws_data = defaultdict(list)
        extra_tags, conflicts = [], []

        for raw_tag in tags:
            tag = normalize_tag(raw_tag)
            canonical_options = self.ontology.resolve(tag)
            if len(canonical_options) > 1:
                conflicts.append(f"Ambiguity: {tag} could be {', '.join(canonical_options)}")
            resolved_tag = canonical_options[0]
            matched = False
            for w in CATEGORIES:
                prefix = f"#{w}/"
                if resolved_tag.startswith(prefix):
                    ws_data[w].append(resolved_tag[len(prefix):])
                    matched = True
                    break
            if not matched:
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

    def link_similar_topics(self, threshold: int = 2):
        # `Me` is injected into every topic's `who` by canonical.normalize_category,
        # so it's not a real similarity signal — strip it (and `n/a`) before
        # comparing, otherwise every pair scores +1 on `who` for free.
        NOISE = {"Me", "n/a"}
        topics = [n for n, d in self.kg.nodes(data=True) if d.get("kind") == "topic"]
        for i, t1 in enumerate(topics):
            for t2 in topics[i + 1:]:
                matches = 0
                shared_info = []
                for w in ["who", "what", "where", "why"]:
                    v1 = set(self.kg.nodes[t1].get(w, [])) - NOISE
                    v2 = set(self.kg.nodes[t2].get(w, [])) - NOISE
                    if not v1 or not v2:
                        continue
                    common = v1 & v2
                    if common:
                        matches += 1
                        shared_info.append(f"{w} ({', '.join(sorted(common))})")
                if matches >= threshold:
                    self.kg.add_edge(t1, t2, kind="similarity", score=matches, shared=shared_info)


class OntologyGraph:
    def __init__(self):
        self.graph = nx.DiGraph()

    def parse(self, content: str):
        from .ontology import parse_ontology
        self.graph = parse_ontology(content)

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
