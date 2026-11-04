"""Benchmark-independent ranking signals for filtered TagGraph candidates."""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from datetime import datetime
from typing import Iterable, Mapping, Sequence

from src.methods.tag_graph.token_comparison import GENERIC_ROOT_TOKENS, comparison_tokens

from .filtering import FusedCandidate, filter_tokens, infer_query_facets


TOKEN_PATTERN = re.compile(r"[a-z0-9]+")
RECENT_CUES = frozenset({"current", "currently", "latest", "now", "recent", "recently", "today"})
OLD_CUES = frozenset({"earliest", "first", "oldest", "originally", "previous", "previously"})
MONTHS = frozenset(
    "january february march april may june july august september october november december "
    "jan feb mar apr jun jul aug sep sept oct nov dec".split()
)
WEEKDAYS = frozenset(
    "monday tuesday wednesday thursday friday saturday sunday".split()
)
STATUS_CUES = {
    "planned": frozenset({"plan", "planned", "planning", "schedule", "scheduled", "intend", "intended"}),
    "completed": frozenset({"complete", "completed", "finish", "finished", "done"}),
    "canceled": frozenset({"cancel", "canceled", "cancelled", "abandon", "abandoned"}),
    "denied": frozenset({"deny", "denied", "never", "not", "no"}),
    "hypothetical": frozenset({"if", "maybe", "might", "possibly", "consider", "considering"}),
}
UPDATE_CUES = frozenset(
    {"changed", "currently", "instead", "latest", "moved", "now", "switched", "updated"}
)
QUESTION_WORDS = frozenset(
    "what when where which who why how did do does is are was were have has had tell".split()
)


@dataclass(frozen=True)
class RankingDocument:
    """Text, tags, and time for one independently rankable unit."""

    unit_id: str
    body_text: str
    tag_paths: frozenset[str]
    faceted_tag_paths: frozenset[str]
    occurred_at: datetime | None = None


@dataclass(frozen=True)
class RankingSignals:
    """Raw, interpretable scores for one query-document pair."""

    body_overlap: float
    body_idf: float
    bm25: float
    phrase_match: float
    exact_rare_term: float
    focus: float
    tag_overlap: float
    tag_idf: float
    tag_specificity: float
    facet_match: float
    source_priority: float
    channel_agreement: float
    recency: float
    query_recency: float
    entity_match: float
    date_match: float
    concept_proximity: float
    status_match: float
    supersession: float

    def as_dict(self) -> dict[str, float]:
        return dict(self.__dict__)


def _surface_tokens(text: str) -> tuple[str, ...]:
    return tuple(TOKEN_PATTERN.findall(text.casefold()))


def _forms(tokens: Iterable[str]) -> frozenset[str]:
    return frozenset(
        form
        for token in tokens
        for form in ((comparison_tokens(token) - GENERIC_ROOT_TOKENS) | {token})
    )


class RankingSignalExtractor:
    """Compute query-document scores using full-case statistics only."""

    def __init__(self, documents: Sequence[RankingDocument]) -> None:
        self.documents = tuple(documents)
        ids = [document.unit_id for document in self.documents]
        if len(ids) != len(set(ids)):
            raise ValueError("Ranking document IDs must be unique")
        self.by_id = {document.unit_id: document for document in self.documents}
        self.body_tokens = {
            document.unit_id: _surface_tokens(document.body_text)
            for document in self.documents
        }
        self.body_token_counts = {
            unit_id: Counter(tokens) for unit_id, tokens in self.body_tokens.items()
        }
        self.body_surface_document_frequency: Counter[str] = Counter()
        for tokens in self.body_tokens.values():
            self.body_surface_document_frequency.update(set(tokens))
        self.body_forms = {
            unit_id: _forms(tokens) for unit_id, tokens in self.body_tokens.items()
        }
        self.body_position_forms = {
            unit_id: tuple(_forms((token,)) for token in tokens)
            for unit_id, tokens in self.body_tokens.items()
        }
        self.tag_tokens = {
            document.unit_id: _surface_tokens(
                " ".join(document.tag_paths).replace("/", " ").replace("_", " ")
            )
            for document in self.documents
        }
        self.tag_forms = {
            unit_id: _forms(tokens) for unit_id, tokens in self.tag_tokens.items()
        }
        self.signatures = {
            unit_id: self.body_forms[unit_id] | self.tag_forms[unit_id]
            for unit_id in ids
        }
        count = len(self.documents)
        surface_document_frequency: Counter[str] = Counter()
        for unit_id in ids:
            surface_document_frequency.update(
                set(self.body_tokens[unit_id]) | set(self.tag_tokens[unit_id])
            )
        self.surface_idf = {
            token: math.log((count + 1) / (1 + document_frequency)) + 1
            for token, document_frequency in surface_document_frequency.items()
        }
        self.body_idf = self._channel_idf(self.body_forms)
        self.tag_idf = self._channel_idf(self.tag_forms)
        lengths = [len(tokens) for tokens in self.body_tokens.values()]
        self.average_body_length = sum(lengths) / len(lengths) if lengths else 0.0
        dated = sorted(
            (document.occurred_at, document.unit_id)
            for document in self.documents
            if document.occurred_at is not None
        )
        denominator = max(1, len(dated) - 1)
        self.recency = {
            unit_id: index / denominator
            for index, (_, unit_id) in enumerate(dated)
        }

    def _channel_idf(
        self, channel: Mapping[str, frozenset[str]]
    ) -> dict[str, float]:
        count = len(channel)
        document_frequency: Counter[str] = Counter()
        for terms in channel.values():
            document_frequency.update(terms)
        return {
            token: math.log((count + 1) / (1 + frequency)) + 1
            for token, frequency in document_frequency.items()
        }

    @staticmethod
    def _matched_query_terms(
        query_terms: frozenset[str], document_forms: frozenset[str]
    ) -> frozenset[str]:
        return frozenset(
            term
            for term in query_terms
            if (((comparison_tokens(term) - GENERIC_ROOT_TOKENS) | {term}) & document_forms)
        )

    def _bm25(self, unit_id: str, query_tokens: tuple[str, ...]) -> float:
        tokens = self.body_tokens[unit_id]
        frequencies = self.body_token_counts[unit_id]
        length_ratio = len(tokens) / self.average_body_length if self.average_body_length else 0.0
        score = 0.0
        count = len(self.documents)
        for token in set(query_tokens):
            frequency = frequencies.get(token, 0)
            if not frequency:
                continue
            document_frequency = self.body_surface_document_frequency[token]
            idf = math.log(1 + (count - document_frequency + 0.5) / (document_frequency + 0.5))
            score += idf * (frequency * 2.5) / (
                frequency + 1.5 * (0.25 + 0.75 * length_ratio)
            )
        return score

    @staticmethod
    def _entity_terms(query: str) -> frozenset[str]:
        words = re.findall(r"\b[A-Za-z][A-Za-z0-9'-]*\b", query)
        return frozenset(
            word.casefold()
            for index, word in enumerate(words)
            if (
                word.isupper()
                or (index > 0 and word[:1].isupper())
            )
            and word.casefold() not in QUESTION_WORDS
            and word.casefold() not in MONTHS
        )

    @staticmethod
    def _date_terms(query_tokens: tuple[str, ...]) -> frozenset[str]:
        return frozenset(
            token
            for token in query_tokens
            if token in MONTHS
            or token in WEEKDAYS
            or (token.isdigit() and len(token) in {1, 2, 4})
        )

    def _concept_proximity(
        self,
        unit_id: str,
        query_terms: frozenset[str],
    ) -> float:
        if len(query_terms) < 2:
            return 0.0
        positions: dict[str, list[int]] = {term: [] for term in query_terms}
        term_forms = {
            term: (comparison_tokens(term) - GENERIC_ROOT_TOKENS) | {term}
            for term in query_terms
        }
        for index, token_forms in enumerate(self.body_position_forms[unit_id]):
            for term in query_terms:
                if token_forms & term_forms[term]:
                    positions[term].append(index)
        present = {term: values for term, values in positions.items() if values}
        if len(present) < 2:
            return 0.0
        events = sorted((position, term) for term, values in present.items() for position in values)
        counts: Counter[str] = Counter()
        left = 0
        best = len(self.body_tokens[unit_id]) or 1
        for right, (position, term) in enumerate(events):
            counts[term] += 1
            while len(counts) == len(present):
                left_position, left_term = events[left]
                best = min(best, position - left_position + 1)
                counts[left_term] -= 1
                if counts[left_term] == 0:
                    del counts[left_term]
                left += 1
        coverage = len(present) / len(query_terms)
        density = len(present) / max(len(present), best)
        return coverage * density

    @staticmethod
    def _status_categories(tokens: Iterable[str]) -> frozenset[str]:
        token_set = frozenset(tokens)
        return frozenset(
            category for category, cues in STATUS_CUES.items() if token_set & cues
        )

    def score_query(
        self,
        query: str,
        provenance: Mapping[str, FusedCandidate],
    ) -> dict[str, RankingSignals]:
        query_surface = _surface_tokens(query)
        query_terms = filter_tokens(query)
        query_bigrams = set(zip(query_surface, query_surface[1:]))
        facets = infer_query_facets(query)
        recent = bool(set(query_surface) & RECENT_CUES) or "most recent" in query.casefold()
        old = bool(set(query_surface) & OLD_CUES) or "used to" in query.casefold()
        current_state = recent or any(
            phrase in query.casefold()
            for phrase in ("where do i live", "where am i", "what is my", "who is my")
        )
        entity_terms = self._entity_terms(query)
        date_terms = self._date_terms(query_surface)
        query_status = self._status_categories(query_surface)
        output = {}
        unknown = set(provenance) - self.by_id.keys()
        if unknown:
            raise ValueError(f"Unknown candidate IDs: {sorted(unknown)}")
        for unit_id in provenance:
            document = self.by_id[unit_id]
            body_matched = self._matched_query_terms(query_terms, self.body_forms[unit_id])
            tag_matched = self._matched_query_terms(query_terms, self.tag_forms[unit_id])
            denominator = max(1, len(query_terms))
            body_idf_denominator = sum(self.body_idf.get(term, 1.0) for term in query_terms) or 1.0
            tag_idf_denominator = sum(self.tag_idf.get(term, 1.0) for term in query_terms) or 1.0
            body_sequence = self.body_tokens[unit_id]
            body_bigrams = set(zip(body_sequence, body_sequence[1:]))
            phrase = len(query_bigrams & body_bigrams) / max(1, len(query_bigrams))
            exact = set(query_surface) & (set(body_sequence) | set(self.tag_tokens[unit_id]))
            rare_numerator = sum(self.surface_idf.get(token, 0.0) for token in exact)
            rare_denominator = sum(self.surface_idf.get(token, 1.0) for token in set(query_surface)) or 1.0
            specificity = 0.0
            for path in document.tag_paths:
                path_forms = _forms(_surface_tokens(path.replace("/", " ").replace("_", " ")))
                if self._matched_query_terms(query_terms, path_forms):
                    specificity = max(specificity, min(1.0, len(path.split("/")) / 5))
            document_facets = {
                path.partition(":")[0] for path in document.faceted_tag_paths
            }
            source = provenance.get(unit_id)
            if source is None:
                source_priority = 0.0
                agreement = 0.0
            else:
                source_priority = (
                    1.0 if source.matched_by_tags else
                    0.65 if source.matched_by_body else
                    0.25 if source.matched_by_facet else 0.0
                )
                agreement = sum((source.matched_by_tags, source.matched_by_body, source.matched_by_facet)) / 3
            recency = self.recency.get(unit_id, 0.5)
            query_recency = recency if recent else (1 - recency if old else 0.0)
            document_surface = set(body_sequence) | set(self.tag_tokens[unit_id])
            entity_match = (
                len(entity_terms & document_surface) / len(entity_terms)
                if entity_terms else 0.0
            )
            document_date_terms = set(document_surface)
            if document.occurred_at is not None:
                document_date_terms.update({
                    str(document.occurred_at.year),
                    str(document.occurred_at.day),
                    document.occurred_at.strftime("%B").casefold(),
                    document.occurred_at.strftime("%A").casefold(),
                })
            date_match = (
                len(date_terms & document_date_terms) / len(date_terms)
                if date_terms else 0.0
            )
            document_status = self._status_categories(body_sequence)
            status_match = (
                len(query_status & document_status) / len(query_status)
                if query_status else 0.0
            )
            update_match = bool(UPDATE_CUES & set(body_sequence)) or "no longer" in document.body_text.casefold()
            supersession = recency * (1.0 if update_match else 0.5) if current_state else 0.0
            output[unit_id] = RankingSignals(
                body_overlap=len(body_matched) / denominator,
                body_idf=sum(self.body_idf.get(term, 1.0) for term in body_matched) / body_idf_denominator,
                bm25=self._bm25(unit_id, query_surface),
                phrase_match=phrase,
                exact_rare_term=rare_numerator / rare_denominator,
                focus=(len(body_matched) / math.sqrt(max(1, len(body_sequence)))),
                tag_overlap=len(tag_matched) / denominator,
                tag_idf=sum(self.tag_idf.get(term, 1.0) for term in tag_matched) / tag_idf_denominator,
                tag_specificity=specificity,
                facet_match=float(bool(facets & document_facets)),
                source_priority=source_priority,
                channel_agreement=agreement,
                recency=recency,
                query_recency=query_recency,
                entity_match=entity_match,
                date_match=date_match,
                concept_proximity=self._concept_proximity(unit_id, query_terms),
                status_match=status_match,
                supersession=supersession,
            )
        return output


def normalize_signals(
    scores: Mapping[str, RankingSignals],
) -> dict[str, dict[str, float]]:
    """Max-normalize each nonnegative signal across the full indexed case."""
    if not scores:
        return {}
    names = tuple(next(iter(scores.values())).as_dict())
    maxima = {
        name: max(signal.as_dict()[name] for signal in scores.values())
        for name in names
    }
    return {
        unit_id: {
            name: (value / maxima[name] if maxima[name] > 0 else 0.0)
            for name, value in signal.as_dict().items()
        }
        for unit_id, signal in scores.items()
    }


def weighted_scores(
    normalized: Mapping[str, Mapping[str, float]],
    weights: Mapping[str, float],
) -> dict[str, float]:
    """Combine normalized signals with explicit nonnegative weights."""
    if any(not math.isfinite(weight) or weight < 0 for weight in weights.values()):
        raise ValueError("weights must be finite and nonnegative")
    return {
        unit_id: sum(weights.get(name, 0.0) * value for name, value in signals.items())
        for unit_id, signals in normalized.items()
    }


def rank_candidates(
    scores: Mapping[str, float], candidates: Iterable[str]
) -> tuple[str, ...]:
    candidate_ids = frozenset(candidates)
    missing = candidate_ids - scores.keys()
    if missing:
        raise ValueError(f"Unknown candidate IDs: {sorted(missing)}")
    return tuple(sorted(candidate_ids, key=lambda unit_id: (-scores[unit_id], unit_id)))


def rank_candidates_diverse(
    scores: Mapping[str, float],
    candidates: Iterable[str],
    signatures: Mapping[str, frozenset[str]],
    *,
    penalty: float,
    similarities: Mapping[tuple[str, str], float] | None = None,
) -> tuple[str, ...]:
    """Greedily penalize candidates similar to already selected candidates."""
    if not math.isfinite(penalty) or not 0 <= penalty <= 1:
        raise ValueError("penalty must be between zero and one")
    remaining = set(candidates)
    if remaining - scores.keys() or remaining - signatures.keys():
        raise ValueError("scores and signatures must cover every candidate")
    selected: list[str] = []
    while remaining:
        def adjusted(unit_id: str) -> tuple[float, float, str]:
            maximum_similarity = 0.0
            for previous in selected:
                key = tuple(sorted((unit_id, previous)))
                if similarities is not None and key in similarities:
                    similarity = similarities[key]
                else:
                    union = signatures[unit_id] | signatures[previous]
                    similarity = (
                        len(signatures[unit_id] & signatures[previous]) / len(union)
                        if union else 0.0
                    )
                maximum_similarity = max(maximum_similarity, similarity)
            return (
                -(scores[unit_id] - penalty * maximum_similarity),
                -scores[unit_id],
                unit_id,
            )
        chosen = min(remaining, key=adjusted)
        selected.append(chosen)
        remaining.remove(chosen)
    return tuple(selected)
