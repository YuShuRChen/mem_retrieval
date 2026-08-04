from datetime import date
from pathlib import Path
from typing import Any, Dict, List, Tuple
import warnings

import networkx as nx

from src.methods.base import Base

from .canonical import get_topic_id, normalize_tag, CATEGORIES
from .models import Note, FiveWs, RetrievalHit, NA
from .notes import parse_note, to_filename, to_note
from .ontology import parse_ontology, to_markdown
from .prompts import format_response, wrap_notes
from .retrieval import retrieve, build_retrieval_context, RetrievalContext


_WARNED_UNRESOLVED: set = set()


def _default_warning(message: str) -> None:
    warnings.warn(message, RuntimeWarning, stacklevel=2)


class TagGraph(Base):
    def __init__(
        self,
        storage_dir: Path,
        filename_len=150,
        llm=None,
        *,
        info_fn=None,
        warning_fn=None,
    ):
        super().__init__(storage_dir, llm)
        self.filename_len = filename_len
        self.info_fn = info_fn or (lambda _message: None)
        self.warning_fn = warning_fn or _default_warning
        self.engine = GraphEngine(warning_fn=self.warning_fn)
        self._dirty = True

    def _refresh_engine(self):
        all_files = self._load_storage("**/*.md")

        ontology = None
        notes = []

        if not all_files:
            self.info_fn("No files found. Creating an empty ontology.")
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

        prefix = f"{field_date.isoformat()}-"
        turn = fields.get("note_ordinal")
        if turn is None:
            turn = sum(
                1 for f in self._load_storage("**/*.md")
                if Path(f["path"]).name.startswith(prefix)
            ) + 1

        tags, content = format_response(response)

        fws = {cat: [] for cat in CATEGORIES}
        has_new_tag = False
        final_tags = []
        for cat, tag in tags:
            try:
                resolved_tag = self.engine.ontology.resolve(tag)[0]  # grabbing first for now
            except ValueError:
                resolved_tag, is_new = self.engine.ontology.add_tag(tag)
                if is_new:
                    has_new_tag = True
            final_tags.append((cat, resolved_tag))
            if cat in CATEGORIES:
                fws[cat].append(resolved_tag)

        for cat in CATEGORIES:
            if not fws[cat] or fws[cat] == [NA]:
                fws[cat] = [NA]
                final_tags.append((cat, NA))

        if has_new_tag:
            self._write_note("ontology.md", self.engine.ontology.to_markdown())

        fws = FiveWs(**fws)

        self._write_note(to_filename(field_date, fws, self.filename_len, turn=turn), to_note(final_tags, f"{prompt}\n{content}"))
        self._dirty = True

    def query(
        self,
        text: str,
        *,
        preference_only: bool | None = None,
    ) -> List[Dict[str, str]]:
        if self._dirty:
            self._refresh_engine()
            self._dirty = False
        hits = self.engine.search(
            text,
            k=5,
            preference_only=preference_only,
        )
        prompt = wrap_notes(text, hits)
        return prompt


class GraphEngine:
    def __init__(self, *, warning_fn=None):
        self.kg = nx.MultiDiGraph()
        self.ontology = OntologyGraph()
        self.warning_fn = warning_fn or _default_warning
        self.retrieval_context: RetrievalContext | None = None

    def build(self, notes: List[Note], ontology: str):
        self.retrieval_context = None
        self.ontology.parse(ontology)
        self.kg.clear()

        topics_map = {}

        for note in notes:
            ws = note.five_ws
            topic_key = ws.to_key()
            if topic_key not in topics_map:
                tid = get_topic_id(note.five_ws)
                topics_map[topic_key] = tid
                self.kg.add_node(tid, kind="topic", **ws.to_dict())

            topic_id = topics_map[topic_key]

            self.kg.add_node(
                note.path,
                kind="file",
                content=note.content,
                date=note.date,
                turn=note.turn,
                extra_tags=list(note.extra_tags),
            )
            self.kg.add_edge(topic_id, note.path, kind="topic-file")

            for cat, tag in note.tags:
                if tag == NA:
                    continue
                try:
                    canonical_tags = self.ontology.resolve(tag)
                except ValueError:
                    key = (str(note.path), tag)
                    if key not in _WARNED_UNRESOLVED:
                        _WARNED_UNRESOLVED.add(key)
                        self.warning_fn(
                            f"Skipping unresolved tag {tag!r} in "
                            f"{note.path.name}"
                        )
                    continue
                if len(canonical_tags) > 1:
                    self.warning_fn(
                        f"Tag {tag} resolved to multiple tags: "
                        f"{canonical_tags}"
                    )
                for canonical_tag in canonical_tags:
                    self.kg.add_node(canonical_tag, kind="tag")
                    self.kg.add_edge(canonical_tag, topic_id, kind="tag-topic")

        self.link_similar_topics()
        self.retrieval_context = build_retrieval_context(
            self.kg,
            self.ontology.graph,
        )

    def get_retrieval_context(self) -> RetrievalContext:
        if self.retrieval_context is None:
            self.retrieval_context = build_retrieval_context(
                self.kg,
                self.ontology.graph,
            )
        return self.retrieval_context

    def search(
        self,
        query: str,
        k: int,
        use_tfidf: bool = True,
        preference_only: bool | None = None,
        **kwargs,
    ) -> List[RetrievalHit]:
        return retrieve(
            query,
            self.kg,
            self.ontology.graph,
            k,
            use_tfidf=use_tfidf,
            preference_only=preference_only,
            context=self.get_retrieval_context(),
            **kwargs,
        )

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
                for cat in CATEGORIES:
                    v1 = {tag for tag in self.kg.nodes[t1].get(cat, [NA]) if "system/" not in tag.lower()}
                    v2 = {tag for tag in self.kg.nodes[t2].get(cat, [NA]) if "system/" not in tag.lower()}
                    if not v1 or not v2 or v1 == {NA} or v2 == {NA}:
                        continue
                    common = v1 & v2
                    if common:
                        matches += 1
                        shared_info.append(f"{cat} ({', '.join(common)})")
                if matches >= threshold:
                    self.kg.add_edge(t1, t2, kind="similarity", score=matches, shared=shared_info)


class OntologyGraph:
    def __init__(self):
        self.graph = nx.DiGraph()

    def parse(self, content: str):
        self.graph = parse_ontology(content)

    def add_tag(self, tag: str) -> Tuple[str, bool]:
        normalized_tag = normalize_tag(tag)
        if normalized_tag in self.graph:
            return normalized_tag, False

        segments = normalized_tag.split("/")
        for i in range(len(segments)):
            current_path = "/".join(segments[:i + 1])
            if current_path not in self.graph:
                self.graph.add_node(current_path, type="canonical")
                if i > 0:
                    parent = "/".join(segments[:i])
                    self.graph.add_edge(parent, current_path, relation="parent-of")
        return normalized_tag, True

    def resolve(self, tag: str) -> List[str]:
        if tag in self.graph:
            return [tag]
        matches = [str(node) for node in self.graph.nodes if str(node).endswith(f"/{tag}")]
        if matches:
            return matches
        raise ValueError(f"Tag not found: {tag}")

    def get_all_tags(self) -> List[str]:
        return list(str(n) for n in self.graph.nodes)

    def to_markdown(self) -> str:
        return to_markdown(self.graph)
