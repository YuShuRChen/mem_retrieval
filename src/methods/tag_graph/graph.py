from datetime import date
from pathlib import Path
from typing import Any, Dict, List, Tuple
import warnings

import networkx as nx

from src.methods.base import Base

from .canonical import get_topic_id, normalize_tag, CATEGORIES
from .models import Note, FiveWs, RetrievalHit, NA
from .notes import parse_note, to_filename, to_note
from .ontology import normalize_alias, parse_ontology, to_markdown
from .prompts import format_response, wrap_notes
from .retrieval import retrieve, build_retrieval_context, RetrievalContext
from .retrieval.strategies import AdaptiveRetrievalStrategy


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
        retrieval_strategy: str = "localized",
        info_fn=None,
        warning_fn=None,
    ):
        super().__init__(storage_dir, llm)
        self.filename_len = filename_len
        self.retrieval_strategy = retrieval_strategy
        self.info_fn = info_fn or (lambda _message: None)
        self.warning_fn = warning_fn or _default_warning
        self.engine = GraphEngine(
            warning_fn=self.warning_fn,
            retrieval_strategy=retrieval_strategy,
        )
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

        aliases_map = fields.get("aliases")
        if aliases_map is None:
            res_obj = fields.get("result")
            if hasattr(res_obj, "aliases") and isinstance(res_obj.aliases, dict):
                aliases_map = res_obj.aliases
        if aliases_map is None and response:
            try:
                from src.methods.tag_graph.prompts import extract_json
                resp_data = extract_json(response)
                if isinstance(resp_data, dict) and isinstance(resp_data.get("aliases"), dict):
                    aliases_map = resp_data.get("aliases")
            except Exception:
                pass

        if not isinstance(aliases_map, dict):
            aliases_map = {}

        fws = {cat: [] for cat in CATEGORIES}
        ontology_changed = False
        final_tags = []
        for cat, tag in tags:
            try:
                resolved_tag = self.engine.ontology.resolve(tag)[0]  # grabbing first for now
            except ValueError:
                resolved_tag, is_new = self.engine.ontology.add_tag(tag)
                if is_new:
                    ontology_changed = True
            final_tags.append((cat, resolved_tag))
            if cat in CATEGORIES:
                fws[cat].append(resolved_tag)

        for cat in CATEGORIES:
            if not fws[cat] or fws[cat] == [NA]:
                fws[cat] = [NA]
                final_tags.append((cat, NA))

        # Validate alias targets before persisting
        for target_tag in aliases_map.keys():
            if not self.engine.ontology.graph.has_node(target_tag) or self.engine.ontology.is_alias(target_tag):
                raise ValueError(f"Cannot add alias for non-existent canonical target: {target_tag}")

        # Persist aliases
        for target_tag, alias_list in aliases_map.items():
            if isinstance(alias_list, (list, tuple, set)):
                for alias_str in alias_list:
                    if isinstance(alias_str, str) and alias_str.strip():
                        added = self.engine.ontology.add_alias(target_tag, alias_str.strip())
                        if added:
                            ontology_changed = True

        if ontology_changed:
            self._write_note("ontology.md", self.engine.ontology.to_markdown())
            self.engine.retrieval_context = None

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
    def __init__(
        self,
        *,
        warning_fn=None,
        retrieval_strategy: str = "localized",
    ):
        self.kg = nx.MultiDiGraph()
        self.ontology = OntologyGraph()
        self.warning_fn = warning_fn or _default_warning
        self.retrieval_strategy = retrieval_strategy
        self.retrieval_context: RetrievalContext | None = None
        self._adaptive_strategy = AdaptiveRetrievalStrategy()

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
                    assert not self.ontology.is_alias(canonical_tag), f"Alias node cannot be attached to KG: {canonical_tag}"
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
        strategy: str | None = None,
        **kwargs,
    ) -> List[RetrievalHit]:
        selected_strategy = strategy or self.retrieval_strategy
        if selected_strategy == "adaptive":
            if kwargs:
                unexpected = ", ".join(sorted(kwargs))
                raise TypeError(
                    "Adaptive retrieval does not accept localized retrieval options: "
                    f"{unexpected}"
                )
            if preference_only is not None:
                raise TypeError("Adaptive retrieval does not support preference_only")
            if use_tfidf is not True:
                raise TypeError("Adaptive retrieval does not support use_tfidf")
            return self._adaptive_strategy.retrieve(
                query=query,
                context=self.get_retrieval_context(),
                limit=k,
            )
        if selected_strategy != "localized":
            raise ValueError(
                f"Unknown TagGraph retrieval strategy: {selected_strategy!r}"
            )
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

    def trace_search(
        self,
        query: str,
        k: int = 5,
        *,
        strategy: str | None = None,
    ):
        """Return an inspectable trace for a production retrieval call.

        Adaptive retrieval is the first traced strategy because its global
        random walk is otherwise difficult to inspect from an evaluation row.
        Additional strategy traces can use this stable engine entry point.
        """
        selected_strategy = strategy or self.retrieval_strategy
        if selected_strategy != "adaptive":
            raise ValueError(
                "Retrieval tracing is currently available only for the "
                "adaptive strategy"
            )
        return self._adaptive_strategy.trace(
            query=query,
            context=self.get_retrieval_context(),
            limit=k,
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
        if normalized_tag in self.graph and self.graph.nodes[normalized_tag].get("type") != "alias":
            return normalized_tag, False

        segments = normalized_tag.split("/")
        for i in range(len(segments)):
            current_path = "/".join(segments[:i + 1])
            if current_path not in self.graph:
                self.graph.add_node(current_path, label=segments[i], type="canonical")
                if i > 0:
                    parent = "/".join(segments[:i])
                    self.graph.add_edge(parent, current_path, relation="parent-of")
        return normalized_tag, True

    def add_alias(self, canonical_tag: str, alias: str) -> bool:
        norm_canonical = normalize_tag(canonical_tag)
        if norm_canonical not in self.graph or self.graph.nodes[norm_canonical].get("type") == "alias":
            raise ValueError(f"Canonical tag not found: {canonical_tag}")

        surface_alias = alias.strip()
        norm_alias = normalize_alias(surface_alias)

        existing_aliases = [
            p for p in self.graph.predecessors(norm_canonical)
            if self.graph.edges[p, norm_canonical].get("relation") == "alias-of"
        ]
        for a_node in existing_aliases:
            a_data = self.graph.nodes[a_node]
            if a_data.get("normalized") == norm_alias or a_data.get("label", "").strip() == surface_alias:
                return False

        alias_node_id = f"alias:{norm_canonical}:{norm_alias}"
        self.graph.add_node(
            alias_node_id,
            label=surface_alias,
            normalized=norm_alias,
            canonical=norm_canonical,
            type="alias"
        )
        self.graph.add_edge(alias_node_id, norm_canonical, relation="alias-of")
        return True

    def resolve_alias(self, alias: str) -> List[str]:
        surface_alias = alias.strip()
        norm_alias = normalize_alias(surface_alias)
        lower_alias = surface_alias.lower()

        canonical_targets = set()
        for node, data in self.graph.nodes(data=True):
            if data.get("type") == "alias":
                a_label = data.get("label", "").strip().lower()
                a_norm = data.get("normalized", "")
                if a_label == lower_alias or a_norm == norm_alias:
                    target = data.get("canonical")
                    if target and target in self.graph:
                        canonical_targets.add(target)

        return sorted(list(canonical_targets))

    def is_alias(self, node: str) -> bool:
        return node in self.graph and self.graph.nodes[node].get("type") == "alias"

    def is_canonical(self, node: str) -> bool:
        return node in self.graph and self.graph.nodes[node].get("type") != "alias"

    def canonical_nodes(self) -> List[str]:
        return sorted([
            str(n) for n, d in self.graph.nodes(data=True)
            if d.get("type") != "alias"
        ])

    def get_aliases(self, canonical_tag: str) -> List[str]:
        norm_canonical = normalize_tag(canonical_tag)
        if norm_canonical not in self.graph:
            return []
        alias_preds = [
            p for p in self.graph.predecessors(norm_canonical)
            if self.graph.edges[p, norm_canonical].get("relation") == "alias-of"
        ]
        labels = [self.graph.nodes[a].get("label", "") for a in alias_preds if "label" in self.graph.nodes[a]]
        return sorted(labels)

    def resolve(self, tag: str) -> List[str]:
        norm_tag = normalize_tag(tag)

        # 1. Exact canonical ontology path match
        if norm_tag in self.graph and self.graph.nodes[norm_tag].get("type") != "alias":
            return [norm_tag]
        if tag in self.graph and self.graph.nodes[tag].get("type") != "alias":
            return [tag]

        # 2. Known alias match
        alias_resolutions = self.resolve_alias(tag)
        if alias_resolutions:
            return alias_resolutions

        # 3. Existing canonical leaf-name matching behavior
        matches = [
            str(node) for node, d in self.graph.nodes(data=True)
            if d.get("type") != "alias" and (str(node).endswith(f"/{norm_tag}") or str(node) == norm_tag)
        ]
        if matches:
            return sorted(list(set(matches)))

        raise ValueError(f"Tag not found: {tag}")

    def get_all_tags(self) -> List[str]:
        return sorted([
            str(n) for n, d in self.graph.nodes(data=True)
            if d.get("type") != "alias"
        ])

    def to_markdown(self) -> str:
        return to_markdown(self.graph)
