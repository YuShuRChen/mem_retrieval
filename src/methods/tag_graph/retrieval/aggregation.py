import collections
from typing import Dict, List, Set, Tuple
import networkx as nx

from src.methods.tag_graph.preference import is_preference_tag

from .config import LocalizedRetrievalConfig
from .context import CorpusView, RetrievalContext
from .contracts import NodeId, SelectedQueryTag, TagScoreResult
from .corpus_stats import find_topic_of_file
from .ontology_expansion import (
    get_directional_relationship,
    get_related_tags_with_distances,
)

TOPIC_WALK_DIST = 2


def score_tag_matches(
    *,
    selected_query_tags: Tuple[SelectedQueryTag, ...],
    context: RetrievalContext,
    corpus: CorpusView,
    config: LocalizedRetrievalConfig,
    preference_only: bool,
) -> TagScoreResult:
    """Aggregates tag contributions per file node using additive or max-per-branch scoring."""
    ontology = context.ontology_graph
    kg = context.knowledge_graph
    files = corpus.files
    idf_tag = corpus.tag_idf
    file_tags = corpus.file_tags

    scores: dict = {}

    def _bucket(path: NodeId, topic_id: str) -> dict:
        if path not in scores:
            scores[path] = {
                "tag_score": 0.0,
                "direct_contrib": 0.0,
                "ancestor_contrib": 0.0,
                "descendant_contrib": 0.0,
                "sibling_contrib": 0.0,
                "matched_tags": [],
                "expansion": [],
                "reasons": [],
                "branches_used": set(),
                "redundant_removed": False,
                "suggestions": [],
            }
        return scores[path]

    if config.max_per_branch and selected_query_tags:
        branch_qtags: Dict[str, List[Tuple[str, float]]] = collections.defaultdict(list)
        for sqt in selected_query_tags:
            branch_qtags[sqt.branch].append((str(sqt.tag), sqt.match_score))

        denom = sum(sqt.match_score * (idf_tag.get(sqt.tag, 1.0) if config.enable_tag_idf else 1.0) for sqt in selected_query_tags)

        for fpath in files:
            topic_node = context.topic_by_file.get(fpath)
            topic_id = str(topic_node) if topic_node is not None else ""
            s = _bucket(fpath, topic_id)
            n_tags = file_tags.get(fpath, set())

            for branch, q_list in branch_qtags.items():
                max_branch_contrib = 0.0
                best_reason = None
                branch_has_contrib = False

                for q_tag, q_sim in q_list:
                    for t in n_tags:
                        rel = get_directional_relationship(q_tag, str(t), ontology)
                        if rel == "sibling" and not config.enable_siblings:
                            continue
                        rw = config.rel_weights.get(rel, 0.0)
                        if rw <= 0.0:
                            continue

                        t_idf = idf_tag.get(t, 1.0) if config.enable_tag_idf else 1.0
                        contrib = q_sim * t_idf * rw

                        if contrib > max_branch_contrib:
                            if max_branch_contrib > 0.0:
                                s["redundant_removed"] = True
                            max_branch_contrib = contrib
                            branch_has_contrib = True
                            best_reason = f"Branch {branch}: match on {t} ({rel}, weight={rw:.2f}, sim={q_sim:.2f})"

                            if rel == "direct":
                                s["direct_contrib"] += contrib
                                s["matched_tags"].append(str(t))
                            elif rel == "descendant":
                                s["descendant_contrib"] += contrib
                                s["expansion"].append(str(t))
                            elif rel == "ancestor":
                                s["ancestor_contrib"] += contrib
                                s["expansion"].append(str(t))
                            elif rel == "sibling":
                                s["sibling_contrib"] += contrib
                                s["expansion"].append(str(t))

                if branch_has_contrib:
                    s["tag_score"] += max_branch_contrib
                    s["branches_used"].add(branch)
                    if best_reason:
                        s["reasons"].append(best_reason)

        if config.enable_normalization and denom > 0:
            for fpath in files:
                if fpath in scores:
                    scores[fpath]["tag_score"] /= denom

    else:
        for sqt in selected_query_tags:
            q_tag = str(sqt.tag)
            q_sim = sqt.match_score
            branch = sqt.branch

            if preference_only and is_preference_tag(q_tag):
                canonical_onto = {
                    str(node) for node, d in ontology.nodes(data=True)
                    if d.get("type") != "alias"
                }
                preference_tags = {
                    node for node in canonical_onto | set(kg.nodes)
                    if is_preference_tag(str(node))
                }
                related_map = {
                    tag: max(0, len(tag.split("/")) - len(q_tag.split("/")))
                    for tag in preference_tags
                    if tag == q_tag or tag.startswith(f"{q_tag}/")
                }
            else:
                related_map = get_related_tags_with_distances(ontology, q_tag, max_dist=TOPIC_WALK_DIST)

            for tag, dist in related_map.items():
                if tag not in kg:
                    continue
                rel = get_directional_relationship(q_tag, tag, ontology)
                if rel == "sibling" and not config.enable_siblings:
                    continue

                t_idf = idf_tag.get(tag, 1.0) if config.enable_tag_idf else 1.0
                rel_w = config.rel_weights.get(rel, 1.0 / (dist + 1))

                for topic_id in kg.successors(tag):
                    e = kg.get_edge_data(tag, topic_id)
                    if not any(d.get("kind") == "tag-topic" for d in e.values()):
                        continue
                    for fpath in kg.successors(topic_id):
                        if fpath not in files:
                            continue
                        fe = kg.get_edge_data(topic_id, fpath)
                        if not any(d.get("kind") == "topic-file" for d in fe.values()):
                            continue

                        s = _bucket(fpath, str(topic_id))
                        contrib = q_sim * t_idf * rel_w
                        s["tag_score"] += contrib
                        s["branches_used"].add(branch)

                        if dist == 0:
                            s["matched_tags"].append(tag)
                            s["direct_contrib"] += contrib
                            s["reasons"].append(f"Direct match on {tag}")
                        else:
                            s["expansion"].append(tag)
                            if rel == "ancestor": s["ancestor_contrib"] += contrib
                            elif rel == "descendant": s["descendant_contrib"] += contrib
                            elif rel == "sibling": s["sibling_contrib"] += contrib
                            s["reasons"].append(f"Related via {tag} (dist={dist} from {q_tag})")

                        for c in kg.nodes[topic_id].get("conflicts", []):
                            s["suggestions"].append(c)

    tag_scores_by_file = {}
    direct_contrib_by_file = {}
    ancestor_contrib_by_file = {}
    descendant_contrib_by_file = {}
    sibling_contrib_by_file = {}
    matched_tags_by_file = {}
    expansion_tags_by_file = {}
    reasons_by_file = {}
    branches_used_by_file = {}
    redundant_removed_by_file = {}
    suggestions_by_file = {}

    for fpath in files:
        if fpath in scores:
            data = scores[fpath]
            tag_scores_by_file[fpath] = data["tag_score"]
            direct_contrib_by_file[fpath] = data["direct_contrib"]
            ancestor_contrib_by_file[fpath] = data["ancestor_contrib"]
            descendant_contrib_by_file[fpath] = data["descendant_contrib"]
            sibling_contrib_by_file[fpath] = data["sibling_contrib"]
            matched_tags_by_file[fpath] = tuple(data["matched_tags"])
            expansion_tags_by_file[fpath] = tuple(data["expansion"])
            reasons_by_file[fpath] = tuple(data["reasons"])
            branches_used_by_file[fpath] = tuple(data["branches_used"])
            redundant_removed_by_file[fpath] = data["redundant_removed"]
            suggestions_by_file[fpath] = tuple(data["suggestions"])

    return TagScoreResult(
        tag_scores_by_file=tag_scores_by_file,
        direct_contrib_by_file=direct_contrib_by_file,
        ancestor_contrib_by_file=ancestor_contrib_by_file,
        descendant_contrib_by_file=descendant_contrib_by_file,
        sibling_contrib_by_file=sibling_contrib_by_file,
        matched_tags_by_file=matched_tags_by_file,
        expansion_tags_by_file=expansion_tags_by_file,
        reasons_by_file=reasons_by_file,
        branches_used_by_file=branches_used_by_file,
        redundant_removed_by_file=redundant_removed_by_file,
        suggestions_by_file=suggestions_by_file,
    )
