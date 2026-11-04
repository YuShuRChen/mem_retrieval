"""Capabilities for retrieval methods exposed by evaluation commands."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal


MethodKind = Literal["document_retriever", "native_memory_system"]


@dataclass(frozen=True)
class RetrievalMethodSpec:
    name: str
    kind: MethodKind
    supported_document_views: tuple[str, ...]
    implemented: bool = True
    description: str = ""


METHOD_REGISTRY = {
    "bm25": RetrievalMethodSpec(
        name="bm25",
        kind="document_retriever",
        supported_document_views=("raw_turn", "raw_session"),
        description="Dependency-free Okapi BM25 over original benchmark text.",
    ),
    "tfidf": RetrievalMethodSpec(
        name="tfidf",
        kind="document_retriever",
        supported_document_views=("raw_turn", "raw_session"),
        description="Smoothed TF-IDF cosine similarity over original benchmark text.",
    ),
    "tag_graph": RetrievalMethodSpec(
        name="tag_graph",
        kind="native_memory_system",
        supported_document_views=("native",),
        description="Localized TagGraph retrieval over TagGraph memories.",
    ),
    "tag_graph_tfidf": RetrievalMethodSpec(
        name="tag_graph_tfidf",
        kind="native_memory_system",
        supported_document_views=("native",),
        description="Localized TagGraph retrieval with lexical body scoring.",
    ),
    "adaptive_graph": RetrievalMethodSpec(
        name="adaptive_graph",
        kind="native_memory_system",
        supported_document_views=("native",),
        description="TagGraph adaptive diffusion strategy.",
    ),
    "amem": RetrievalMethodSpec(
        name="amem",
        kind="native_memory_system",
        supported_document_views=("native",),
        implemented=False,
        description=(
            "Reserved for an official A-MEM reproduction adapter with source "
            "provenance; the vendored convenience library is not the paper's "
            "reproduction implementation."
        ),
    ),
}


def get_method_spec(name: str) -> RetrievalMethodSpec:
    normalized = name.strip().lower().replace("-", "_")
    try:
        return METHOD_REGISTRY[normalized]
    except KeyError as exc:
        raise ValueError(
            f"Unknown retrieval method: {name}. Supported: {tuple(METHOD_REGISTRY)}"
        ) from exc


def validate_method_view(name: str, document_view: str) -> RetrievalMethodSpec:
    spec = get_method_spec(name)
    normalized_view = document_view.strip().lower().replace("-", "_")
    if not spec.implemented:
        raise ValueError(f"Retrieval method {spec.name!r} is not implemented: {spec.description}")
    if normalized_view not in spec.supported_document_views:
        raise ValueError(
            f"Retrieval method {spec.name!r} does not support document view "
            f"{document_view!r}; supported: {spec.supported_document_views}"
        )
    return spec


def methods_for_kind(kind: MethodKind, *, implemented_only: bool = True) -> tuple[str, ...]:
    return tuple(
        name
        for name, spec in METHOD_REGISTRY.items()
        if spec.kind == kind and (spec.implemented or not implemented_only)
    )
