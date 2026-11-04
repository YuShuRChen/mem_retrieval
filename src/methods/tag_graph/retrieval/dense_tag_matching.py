"""Reusable dense query-to-tag matching with persistent text embeddings."""

from __future__ import annotations

import hashlib
import json
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Literal, Mapping, Sequence

import numpy as np

from .neural_ranking import DEFAULT_EMBEDDING_MODELS, DEFAULT_MODEL_CACHE
from .tag_candidates import RankedTagCandidate, TagNode


DenseTagRepresentation = Literal["full_path", "level_max"]
DEFAULT_DENSE_TAG_MODEL = DEFAULT_EMBEDDING_MODELS[0]
DEFAULT_TAG_EMBEDDING_CACHE = DEFAULT_MODEL_CACHE.parent / "tag_embeddings"


def readable_full_path(node: TagNode) -> str:
    """Render one complete hierarchical tag as model-facing natural text."""
    path = " > ".join(
        component.replace("_", " ")
        for component in node.path.split("/")
        if component
    )
    return f"{node.facet.replace('_', ' ')}: {path}"


def readable_levels(node: TagNode) -> tuple[str, ...]:
    """Render each hierarchy component independently while retaining its facet."""
    facet = node.facet.replace("_", " ")
    return tuple(
        f"{facet}: {component.replace('_', ' ')}"
        for component in node.path.split("/")
        if component
    )


def leaf_tag_nodes(nodes: Iterable[TagNode]) -> tuple[TagNode, ...]:
    """Return complete tag paths that directly label at least one candidate."""
    return tuple(node for node in nodes if node.exact_session_ids)


def required_tag_texts(nodes: Iterable[TagNode]) -> frozenset[str]:
    """Return every model-facing string needed by both dense representations."""
    leaves = leaf_tag_nodes(nodes)
    return frozenset(
        text
        for node in leaves
        for text in (readable_full_path(node), *readable_levels(node))
    )


def _slug(value: str) -> str:
    return re.sub(r"[^a-zA-Z0-9._-]+", "--", value).strip("-")


def _cached_revision(model_name: str, cache_dir: Path) -> str | None:
    ref = cache_dir / f"models--{model_name.replace('/', '--')}" / "refs" / "main"
    return ref.read_text(encoding="utf-8").strip() if ref.is_file() else None


@dataclass(frozen=True)
class CachedEmbeddings:
    embeddings: Mapping[str, np.ndarray]
    cache_path: Path
    cache_hit: bool
    elapsed_seconds: float
    size_bytes: int


class DenseTextEncoder:
    """Pinned SentenceTransformer encoder with content-addressed tag caches."""

    def __init__(
        self,
        model_name: str = DEFAULT_DENSE_TAG_MODEL,
        *,
        device: str = "cpu",
        batch_size: int = 128,
        model_cache: Path | str = DEFAULT_MODEL_CACHE,
        embedding_cache: Path | str = DEFAULT_TAG_EMBEDDING_CACHE,
        local_files_only: bool = True,
    ) -> None:
        from sentence_transformers import SentenceTransformer

        self.model_name = model_name
        self.device = device
        self.batch_size = batch_size
        self.model_cache = Path(model_cache).expanduser().resolve()
        self.embedding_cache = Path(embedding_cache).expanduser().resolve()
        self.model_cache.mkdir(parents=True, exist_ok=True)
        self.embedding_cache.mkdir(parents=True, exist_ok=True)
        started = time.perf_counter()
        self.model = SentenceTransformer(
            model_name,
            device=device,
            cache_folder=str(self.model_cache),
            local_files_only=local_files_only,
        )
        self.model.eval()
        self.load_seconds = time.perf_counter() - started
        self.parameter_count = sum(
            parameter.numel() for parameter in self.model.parameters()
        )
        self.revision = _cached_revision(model_name, self.model_cache)
        self.model.encode(
            ["warm up"],
            batch_size=1,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )

    def _fingerprint(self, texts: Sequence[str]) -> str:
        digest = hashlib.sha256()
        digest.update(self.model_name.encode())
        digest.update(b"\0")
        digest.update((self.revision or "unknown").encode())
        for text in texts:
            digest.update(b"\0")
            digest.update(text.encode())
        return digest.hexdigest()

    def encode_tag_texts(
        self,
        texts: Iterable[str],
        *,
        namespace: str,
    ) -> CachedEmbeddings:
        """Load or build one normalized embedding per unique tag string."""
        ordered = tuple(sorted(set(texts)))
        fingerprint = self._fingerprint(ordered)
        directory = self.embedding_cache / _slug(self.model_name)
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / f"{_slug(namespace)}-{fingerprint[:16]}.npz"
        metadata_path = path.with_suffix(".json")
        started = time.perf_counter()
        cache_hit = path.is_file()
        if cache_hit:
            with np.load(path, allow_pickle=False) as archive:
                stored = tuple(str(value) for value in archive["texts"].tolist())
                matrix = np.asarray(archive["embeddings"], dtype=np.float32)
            if stored != ordered:
                raise ValueError(f"tag embedding cache text mismatch: {path}")
        else:
            matrix = np.asarray(
                self.model.encode(
                    list(ordered),
                    batch_size=self.batch_size,
                    normalize_embeddings=True,
                    convert_to_numpy=True,
                    show_progress_bar=False,
                ),
                dtype=np.float32,
            )
            temporary = path.with_suffix(".npz.tmp")
            with temporary.open("wb") as handle:
                np.savez_compressed(
                    handle,
                    texts=np.asarray(ordered),
                    embeddings=matrix,
                )
            temporary.replace(path)
            metadata_path.write_text(
                json.dumps(
                    {
                        "model": self.model_name,
                        "revision": self.revision,
                        "namespace": namespace,
                        "text_count": len(ordered),
                        "dimensions": int(matrix.shape[1]) if matrix.ndim == 2 else 0,
                        "content_sha256": fingerprint,
                    },
                    indent=2,
                )
                + "\n",
                encoding="utf-8",
            )
        elapsed = time.perf_counter() - started
        return CachedEmbeddings(
            embeddings={text: matrix[index] for index, text in enumerate(ordered)},
            cache_path=path,
            cache_hit=cache_hit,
            elapsed_seconds=elapsed,
            size_bytes=path.stat().st_size,
        )

    def encode_queries(self, texts: Sequence[str]) -> tuple[np.ndarray, float]:
        """Encode a query batch and return normalized vectors plus elapsed time."""
        started = time.perf_counter()
        matrix = self.model.encode(
            list(texts),
            batch_size=self.batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return np.asarray(matrix, dtype=np.float32), time.perf_counter() - started

    def measure_single_query_latency(
        self,
        texts: Sequence[str],
        *,
        limit: int = 100,
    ) -> tuple[float, int]:
        """Measure warm one-query-at-a-time latency on a deterministic sample."""
        sample = tuple(texts[:limit])
        if not sample:
            return 0.0, 0
        started = time.perf_counter()
        for text in sample:
            self.model.encode(
                [text],
                batch_size=1,
                normalize_embeddings=True,
                convert_to_numpy=True,
                show_progress_bar=False,
            )
        return (time.perf_counter() - started) / len(sample), len(sample)


@dataclass(frozen=True)
class DenseTagIndex:
    """Dense matrices for complete-path and independent-level tag scoring."""

    nodes: tuple[TagNode, ...]
    full_path_embeddings: np.ndarray
    level_embeddings: np.ndarray
    level_owner: np.ndarray

    @classmethod
    def build(
        cls,
        nodes: Iterable[TagNode],
        embeddings: Mapping[str, np.ndarray],
    ) -> "DenseTagIndex":
        leaves = leaf_tag_nodes(nodes)
        if not leaves:
            return cls(
                (),
                np.empty((0, 0), dtype=np.float32),
                np.empty((0, 0), dtype=np.float32),
                np.empty((0,), dtype=np.int64),
            )
        full = np.stack(
            [embeddings[readable_full_path(node)] for node in leaves]
        ).astype(np.float32, copy=False)
        level_vectors: list[np.ndarray] = []
        owners: list[int] = []
        for index, node in enumerate(leaves):
            for text in readable_levels(node):
                level_vectors.append(embeddings[text])
                owners.append(index)
        return cls(
            leaves,
            full,
            np.stack(level_vectors).astype(np.float32, copy=False),
            np.asarray(owners, dtype=np.int64),
        )

    def scores(
        self,
        query_embedding: np.ndarray,
        *,
        representation: DenseTagRepresentation,
    ) -> np.ndarray:
        if not self.nodes:
            return np.empty((0,), dtype=np.float32)
        if representation == "full_path":
            return self.full_path_embeddings @ query_embedding
        if representation != "level_max":
            raise ValueError(f"unknown dense tag representation: {representation}")
        level_scores = self.level_embeddings @ query_embedding
        scores = np.full((len(self.nodes),), -np.inf, dtype=np.float32)
        np.maximum.at(scores, self.level_owner, level_scores)
        return scores

    def ranked(
        self,
        query_embedding: np.ndarray,
        *,
        representation: DenseTagRepresentation,
        threshold: float,
    ) -> tuple[RankedTagCandidate, ...]:
        """Return complete tag paths meeting an absolute cosine threshold."""
        scores = self.scores(query_embedding, representation=representation)
        selected = [
            RankedTagCandidate(
                node=node,
                score=float(score),
                matched_query_terms=frozenset(),
                session_ids=node.exact_session_ids,
            )
            for node, score in zip(self.nodes, scores, strict=True)
            if float(score) >= threshold
        ]
        selected.sort(
            key=lambda candidate: (
                -candidate.score,
                len(candidate.session_ids),
                -candidate.node.depth,
                candidate.node.node_id,
            )
        )
        return tuple(selected)
