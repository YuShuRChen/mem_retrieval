"""Optional local neural ranking signals for TagGraph candidates.

The classes in this module do not participate in candidate generation.  They
score an already-frozen candidate set and keep model loading optional so the
default deterministic retriever has no neural runtime dependency.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence

from .ranking_signals import RankingDocument


DEFAULT_EMBEDDING_MODELS = (
    "sentence-transformers/all-MiniLM-L6-v2",
    "BAAI/bge-small-en-v1.5",
)
DEFAULT_CROSS_ENCODER_MODELS = (
    "cross-encoder/ms-marco-TinyBERT-L2-v2",
    "cross-encoder/ms-marco-MiniLM-L6-v2",
)
DEFAULT_NLI_MODEL = "cross-encoder/nli-MiniLM2-L6-H768"
DEFAULT_SPACY_MODEL = "en_core_web_sm"
DEFAULT_MODEL_CACHE = (
    Path(__file__).resolve().parents[4] / "data/model_cache/huggingface"
)


def _model_cache(path: Path | str | None) -> str:
    resolved = Path(path or DEFAULT_MODEL_CACHE).expanduser().resolve()
    resolved.mkdir(parents=True, exist_ok=True)
    return str(resolved)


def document_text(document: RankingDocument, *, field: str = "combined") -> str:
    """Create one explicit text field consumed by neural scorers."""
    tags = " | ".join(sorted(document.tag_paths))
    if field == "tags":
        return tags
    if field == "body":
        return document.body_text
    if field != "combined":
        raise ValueError(f"unknown embedding field: {field}")
    if tags and document.body_text:
        return f"Tags: {tags}\nNote: {document.body_text}"
    return document.body_text or tags


def minmax_normalize(scores: Mapping[str, float]) -> dict[str, float]:
    """Normalize finite scores to [0, 1], preserving deterministic ties."""
    if not scores:
        return {}
    if any(not math.isfinite(value) for value in scores.values()):
        raise ValueError("neural scores must be finite")
    low = min(scores.values())
    high = max(scores.values())
    if high == low:
        return {unit_id: 0.0 for unit_id in scores}
    width = high - low
    return {unit_id: (value - low) / width for unit_id, value in scores.items()}


def fuse_scores(
    deterministic: Mapping[str, float],
    neural: Mapping[str, float],
    *,
    neural_weight: float,
) -> dict[str, float]:
    """Linearly combine two normalized score maps over identical units."""
    if not 0 <= neural_weight <= 1:
        raise ValueError("neural_weight must be between zero and one")
    if deterministic.keys() != neural.keys():
        raise ValueError("deterministic and neural scores must cover identical units")
    return {
        unit_id: (1 - neural_weight) * deterministic[unit_id]
        + neural_weight * neural[unit_id]
        for unit_id in deterministic
    }


@dataclass(frozen=True)
class TimedScores:
    scores: Mapping[str, float]
    elapsed_seconds: float
    pairs_scored: int


class EmbeddingSimilarityRanker:
    """Bi-encoder cosine similarity with document embeddings built once."""

    family = "embedding"

    def __init__(
        self,
        model_name: str,
        *,
        device: str = "cpu",
        batch_size: int = 64,
        cache_dir: Path | str | None = None,
        local_files_only: bool = False,
        query_prefix: str = "",
    ) -> None:
        from sentence_transformers import SentenceTransformer

        started = time.perf_counter()
        self.model_name = model_name
        self.device = device
        self.batch_size = batch_size
        self.query_prefix = query_prefix
        self.cache_dir = _model_cache(cache_dir)
        self.model = SentenceTransformer(
            model_name,
            device=device,
            cache_folder=self.cache_dir,
            local_files_only=local_files_only,
        )
        self.load_seconds = time.perf_counter() - started
        self.parameter_count = sum(parameter.numel() for parameter in self.model.parameters())
        self._embeddings = None
        self._ids: tuple[str, ...] = ()
        self._row_by_id: dict[str, int] = {}

        # Trigger lazy kernels and tokenizer setup before measuring query time.
        self.model.encode(
            ["warm up"], batch_size=1, normalize_embeddings=True,
            convert_to_numpy=True, show_progress_bar=False,
        )

    def index(self, documents: Sequence[RankingDocument]) -> float:
        started = time.perf_counter()
        self._ids = tuple(document.unit_id for document in documents)
        self._row_by_id = {unit_id: index for index, unit_id in enumerate(self._ids)}
        self._embeddings = self.model.encode(
            [document_text(document) for document in documents],
            batch_size=self.batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return time.perf_counter() - started

    def score(self, query: str, candidate_ids: Sequence[str]) -> TimedScores:
        if self._embeddings is None:
            raise RuntimeError("index() must be called before score()")
        started = time.perf_counter()
        query_embedding = self.model.encode(
            [self.query_prefix + query], batch_size=1, normalize_embeddings=True,
            convert_to_numpy=True, show_progress_bar=False,
        )[0]
        scores = {
            unit_id: float(self._embeddings[self._row_by_id[unit_id]] @ query_embedding)
            for unit_id in candidate_ids
        }
        return TimedScores(scores, time.perf_counter() - started, len(candidate_ids))


@dataclass(frozen=True)
class TimedFieldScores:
    """Cosine scores for several independently embedded document fields."""

    scores: Mapping[str, Mapping[str, float]]
    elapsed_seconds: float
    pairs_scored: int


class MultiFieldEmbeddingRanker:
    """One local bi-encoder with separate tag, body, and combined indexes."""

    family = "embedding"

    def __init__(
        self,
        model_name: str,
        *,
        fields: Sequence[str] = ("tags", "body", "combined"),
        device: str = "cpu",
        batch_size: int = 64,
        cache_dir: Path | str | None = None,
        local_files_only: bool = False,
        query_prefix: str = "",
    ) -> None:
        from sentence_transformers import SentenceTransformer

        invalid = set(fields) - {"tags", "body", "combined"}
        if invalid:
            raise ValueError(f"unknown embedding fields: {', '.join(sorted(invalid))}")
        if not fields:
            raise ValueError("at least one embedding field is required")
        started = time.perf_counter()
        self.model_name = model_name
        self.fields = tuple(dict.fromkeys(fields))
        self.device = device
        self.batch_size = batch_size
        self.query_prefix = query_prefix
        self.cache_dir = _model_cache(cache_dir)
        self.model = SentenceTransformer(
            model_name,
            device=device,
            cache_folder=self.cache_dir,
            local_files_only=local_files_only,
        )
        self.load_seconds = time.perf_counter() - started
        self.parameter_count = sum(parameter.numel() for parameter in self.model.parameters())
        self.max_sequence_length = int(self.model.max_seq_length)
        self._embeddings: dict[str, object] = {}
        self._ids: tuple[str, ...] = ()
        self._row_by_id: dict[str, int] = {}
        self.model.encode(
            ["warm up"], batch_size=1, normalize_embeddings=True,
            convert_to_numpy=True, show_progress_bar=False,
        )

    def index(self, documents: Sequence[RankingDocument]) -> Mapping[str, float]:
        self._ids = tuple(document.unit_id for document in documents)
        if len(self._ids) != len(set(self._ids)):
            raise ValueError("ranking document IDs must be unique")
        self._row_by_id = {unit_id: index for index, unit_id in enumerate(self._ids)}
        elapsed: dict[str, float] = {}
        for field in self.fields:
            started = time.perf_counter()
            self._embeddings[field] = self.model.encode(
                [document_text(document, field=field) for document in documents],
                batch_size=self.batch_size,
                normalize_embeddings=True,
                convert_to_numpy=True,
                show_progress_bar=False,
            )
            elapsed[field] = time.perf_counter() - started
        return elapsed

    def score_fields(
        self,
        query: str,
        candidate_ids: Sequence[str],
    ) -> TimedFieldScores:
        if set(self._embeddings) != set(self.fields):
            raise RuntimeError("index() must be called before score_fields()")
        started = time.perf_counter()
        query_embedding = self.model.encode(
            [self.query_prefix + query], batch_size=1, normalize_embeddings=True,
            convert_to_numpy=True, show_progress_bar=False,
        )[0]
        scores = {
            field: {
                unit_id: float(embeddings[self._row_by_id[unit_id]] @ query_embedding)  # type: ignore[index,operator]
                for unit_id in candidate_ids
            }
            for field, embeddings in self._embeddings.items()
        }
        return TimedFieldScores(
            scores=scores,
            elapsed_seconds=time.perf_counter() - started,
            pairs_scored=len(candidate_ids) * len(self.fields),
        )

    def token_count(self, text: str) -> int:
        """Count untruncated model wordpieces, including special tokens."""
        return len(self.model.tokenizer.encode(text, add_special_tokens=True))


class CrossEncoderRanker:
    """Pairwise query-document scorer; every candidate needs a forward pass."""

    family = "cross_encoder"

    def __init__(
        self,
        model_name: str,
        *,
        device: str = "cpu",
        batch_size: int = 32,
        cache_dir: Path | str | None = None,
        local_files_only: bool = False,
    ) -> None:
        from sentence_transformers import CrossEncoder

        started = time.perf_counter()
        self.model_name = model_name
        self.device = device
        self.batch_size = batch_size
        self.cache_dir = _model_cache(cache_dir)
        self.model = CrossEncoder(
            model_name,
            device=device,
            cache_folder=self.cache_dir,
            local_files_only=local_files_only,
        )
        self.load_seconds = time.perf_counter() - started
        self.parameter_count = sum(parameter.numel() for parameter in self.model.model.parameters())
        self._text_by_id: dict[str, str] = {}
        self.model.predict(
            [("warm up query", "warm up document")],
            batch_size=1, show_progress_bar=False,
        )

    def index(self, documents: Sequence[RankingDocument]) -> float:
        started = time.perf_counter()
        self._text_by_id = {
            document.unit_id: document_text(document) for document in documents
        }
        return time.perf_counter() - started

    def score(self, query: str, candidate_ids: Sequence[str]) -> TimedScores:
        started = time.perf_counter()
        predictions = self.model.predict(
            [(query, self._text_by_id[unit_id]) for unit_id in candidate_ids],
            batch_size=self.batch_size,
            show_progress_bar=False,
            convert_to_numpy=True,
        )
        values = predictions.reshape(-1).tolist()
        scores = {
            unit_id: float(value) for unit_id, value in zip(candidate_ids, values, strict=True)
        }
        return TimedScores(scores, time.perf_counter() - started, len(candidate_ids))


class SpacyEntityRanker:
    """Small neural entity detector followed by exact normalized overlap."""

    family = "entity"

    def __init__(self, model_name: str = DEFAULT_SPACY_MODEL) -> None:
        import spacy

        started = time.perf_counter()
        self.model_name = model_name
        self.device = "cpu"
        self.batch_size = 64
        self.nlp = spacy.load(
            model_name,
            disable=("tagger", "parser", "attribute_ruler", "lemmatizer"),
        )
        self.load_seconds = time.perf_counter() - started
        self.parameter_count = self._parameter_count()
        self._entities: dict[str, frozenset[str]] = {}
        self.nlp("warm up in Seattle")

    def _parameter_count(self) -> int | None:
        seen: set[int] = set()
        total = 0
        for node in self.nlp.get_pipe("ner").model.walk():
            for name in node.param_names:
                value = node.get_param(name)
                address = id(value)
                if address not in seen:
                    seen.add(address)
                    total += value.size
        return total or None

    @staticmethod
    def _doc_entities(doc: object) -> frozenset[str]:
        return frozenset(
            " ".join(entity.text.casefold().split())
            for entity in doc.ents  # type: ignore[attr-defined]
            if entity.text.strip()  # type: ignore[attr-defined]
        )

    def index(self, documents: Sequence[RankingDocument]) -> float:
        started = time.perf_counter()
        parsed = self.nlp.pipe(
            (document_text(document) for document in documents),
            batch_size=self.batch_size,
        )
        self._entities = {
            document.unit_id: self._doc_entities(doc)
            for document, doc in zip(documents, parsed, strict=True)
        }
        return time.perf_counter() - started

    def score(self, query: str, candidate_ids: Sequence[str]) -> TimedScores:
        started = time.perf_counter()
        entities = self._doc_entities(self.nlp(query))
        scores = {
            unit_id: (
                len(entities & self._entities[unit_id]) / len(entities)
                if entities else 0.0
            )
            for unit_id in candidate_ids
        }
        return TimedScores(scores, time.perf_counter() - started, len(candidate_ids))


class NliRanker:
    """NLI entailment score minus contradiction score for each candidate."""

    family = "nli"

    def __init__(
        self,
        model_name: str = DEFAULT_NLI_MODEL,
        *,
        device: str = "cpu",
        batch_size: int = 32,
        cache_dir: Path | str | None = None,
        local_files_only: bool = False,
    ) -> None:
        from sentence_transformers import CrossEncoder

        started = time.perf_counter()
        self.model_name = model_name
        self.device = device
        self.batch_size = batch_size
        self.cache_dir = _model_cache(cache_dir)
        self.model = CrossEncoder(
            model_name,
            device=device,
            cache_folder=self.cache_dir,
            local_files_only=local_files_only,
        )
        self.load_seconds = time.perf_counter() - started
        self.parameter_count = sum(parameter.numel() for parameter in self.model.model.parameters())
        labels = {
            int(index): str(label).casefold()
            for index, label in self.model.model.config.id2label.items()
        }
        self.entailment_index = next(
            (index for index, label in labels.items() if "entail" in label), None
        )
        self.contradiction_index = next(
            (index for index, label in labels.items() if "contrad" in label), None
        )
        if self.entailment_index is None or self.contradiction_index is None:
            raise ValueError(f"NLI labels not found in model config: {labels}")
        self._text_by_id: dict[str, str] = {}
        self.model.predict(
            [("A person is in Seattle.", "The person is in Washington.")],
            batch_size=1, show_progress_bar=False, apply_softmax=True,
        )

    def index(self, documents: Sequence[RankingDocument]) -> float:
        started = time.perf_counter()
        self._text_by_id = {
            document.unit_id: document_text(document) for document in documents
        }
        return time.perf_counter() - started

    def score(self, query: str, candidate_ids: Sequence[str]) -> TimedScores:
        started = time.perf_counter()
        predictions = self.model.predict(
            [(self._text_by_id[unit_id], query) for unit_id in candidate_ids],
            batch_size=self.batch_size,
            show_progress_bar=False,
            apply_softmax=True,
            convert_to_numpy=True,
        )
        scores = {
            unit_id: float(row[self.entailment_index] - row[self.contradiction_index])
            for unit_id, row in zip(candidate_ids, predictions, strict=True)
        }
        return TimedScores(scores, time.perf_counter() - started, len(candidate_ids))
