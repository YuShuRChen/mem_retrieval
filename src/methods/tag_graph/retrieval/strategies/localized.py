import math
import re
from typing import Any, Dict, List, Sequence, Set

import src.methods.tag_graph.retrieval as _retrieval_pkg
from src.methods.tag_graph.models import RetrievalHit
from src.methods.tag_graph.util import query_tokens

from ..aggregation import score_tag_matches
from ..config import LocalizedRetrievalConfig
from ..context import CorpusView, RetrievalContext
from ..contracts import NodeId
from ..diagnostics import add_gold_rank_diagnostics, build_file_diagnostics
from ..lexical import score_lexical_overlap
from ..query_matching import select_query_tags

THRESHOLD = 0.0


class LocalizedRetrievalStrategy:
    """Canonical localized retrieval strategy for TagGraph."""

    def retrieve(
        self,
        *,
        query: str,
        context: RetrievalContext,
        config: LocalizedRetrievalConfig,
        limit: int = 3,
        preference_only: bool | None = None,
        gold_evidence_paths: Sequence[str] | None = None,
    ) -> List[RetrievalHit]:
        if preference_only is None:
            preference_only = bool(
                re.search(r"(?<!\w)#preference(?:[/\w.-]*)", query.lower())
            )

        corpus = context.corpus(preference_only=preference_only)
        files = corpus.files
        N = corpus.document_count

        if N == 0 or limit == 0:
            return []

        qtokens = query_tokens(query)
        kg = context.knowledge_graph
        today = _retrieval_pkg.date.today()

        # 1. Select query tags
        selection = select_query_tags(
            query=query,
            context=context,
            corpus=corpus,
            config=config,
            preference_only=preference_only,
        )

        # 2. Score tag matches across files
        tag_scores = score_tag_matches(
            selected_query_tags=selection.selected,
            context=context,
            corpus=corpus,
            config=config,
            preference_only=preference_only,
        )

        # 3. Combine tag scores, lexical overlap, and recency factor per file
        hits: List[RetrievalHit] = []

        for fpath in files:
            t_score = tag_scores.tag_scores_by_file.get(fpath, 0.0)
            c_score = score_lexical_overlap(
                query_tokens=qtokens,
                file_node=fpath,
                corpus=corpus,
                use_tfidf=config.use_tfidf,
            )

            # Check if file has tag contributions, lexical overlap, or score bucket
            has_tag_contrib = fpath in tag_scores.tag_scores_by_file
            has_content_contrib = c_score > 0.0

            if not (has_tag_contrib or has_content_contrib):
                continue

            raw_score = t_score + c_score

            file_node = kg.nodes[fpath]
            file_date = file_node.get("date")
            file_turn = file_node.get("turn", 0)

            recency_factor = 1.0
            if config.enable_recency and file_date:
                days_old = (today - file_date).days
                effective_age = max(0.0, float(days_old) - (file_turn * 0.001))
                recency_factor = 1.0 / (1.0 + 0.1 * math.log(1.0 + effective_age))

            final_score = raw_score * recency_factor

            if final_score >= THRESHOLD:
                node_content = file_node.get("content", "")

                reasons = list(tag_scores.reasons_by_file.get(fpath, ()))
                if c_score > 0:
                    reasons.append(f"TF-IDF overlap {c_score:.2f}")

                days_old_str = f"Turn {file_turn}, {(today - file_date).days} days old" if file_date else f"Turn {file_turn}"
                if config.enable_recency and file_date:
                    reasons.append(f"Temporal weight: {recency_factor:.2f} ({days_old_str})")

                topic_node = context.topic_by_file.get(fpath)
                topic_id = str(topic_node) if topic_node is not None else ""

                suggestions = tag_scores.suggestions_by_file.get(fpath, ())
                suggestion_str = " ".join(list(set(suggestions))) if suggestions else None

                matched_tags = list(set(tag_scores.matched_tags_by_file.get(fpath, ())))
                expansion_tags = list(set(tag_scores.expansion_tags_by_file.get(fpath, ())))

                meta: Dict[str, Any] = {
                    "matched_tags": matched_tags,
                    "expansion": expansion_tags,
                    "extra_tags": file_node.get("extra_tags", []),
                    "comment": f"Topic: {topic_id}. " + "; ".join(reasons),
                    "topic_id": topic_id,
                    "suggestion": suggestion_str,
                }

                if config.debug_diagnostics:
                    meta["diagnostics"] = build_file_diagnostics(
                        file_node=fpath,
                        selection=selection,
                        tag_scores=tag_scores,
                        lexical_score=c_score,
                        recency_multiplier=recency_factor,
                        corpus=corpus,
                    )

                hits.append(
                    RetrievalHit(
                        path=fpath,
                        score=final_score,
                        content=node_content,
                        metadata=meta,
                    )
                )

        hits.sort(key=lambda x: x.score, reverse=True)

        if config.debug_diagnostics and gold_evidence_paths:
            add_gold_rank_diagnostics(
                ranked_hits=hits,
                gold_evidence_paths=gold_evidence_paths,
            )

        return hits[:limit]
