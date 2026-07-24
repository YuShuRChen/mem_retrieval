from typing import Any, Mapping, Optional, Sequence

from src.evaluations.benchmarking.contracts import RetrievedNote


def reciprocal_rank(
    relevance_flags: Sequence[bool],
) -> float:
    """Reciprocal rank of the first relevant note in the list."""
    for i, flag in enumerate(relevance_flags, start=1):
        if flag:
            return 1.0 / i
    return 0.0


def hit_at_k(
    relevance_flags: Sequence[bool],
    k: int,
) -> float:
    """Returns 1.0 if any note up to rank k is relevant, else 0.0."""
    if k <= 0:
        return 0.0
    return 1.0 if any(relevance_flags[:k]) else 0.0


def recall_at_k(
    notes: Sequence[RetrievedNote],
    relevance_flags: Sequence[bool],
    *,
    k: int,
    gold_relevance_count: Optional[int],
) -> Optional[float]:
    """Recall at k matching unique relevant source units found."""
    if gold_relevance_count is None:
        return None
    if gold_relevance_count == 0:
        return 0.0
    if k <= 0:
        return 0.0

    top_k_notes = notes[:k]
    top_k_flags = relevance_flags[:k]

    relevant_units = set()
    for note, flag in zip(top_k_notes, top_k_flags):
        if flag:
            # Prefer source_id, fallback to filename if None
            unit = note.source_id if note.source_id is not None else note.filename
            relevant_units.add(unit)

    return len(relevant_units) / gold_relevance_count


def calculate_retrieval_metrics(
    notes: Sequence[RetrievedNote],
    relevance_flags: Sequence[bool],
    *,
    cutoffs: Sequence[int],
    gold_relevance_count: Optional[int],
) -> Mapping[str, Any]:
    """Calculate retrieval metrics (MRR, Hit@K, Recall@K) for a list of notes."""
    # Ensure flag length matches note length
    if len(notes) != len(relevance_flags):
        raise ValueError(
            f"Notes length ({len(notes)}) must match relevance flags length ({len(relevance_flags)})"
        )

    results = {}
    results["mrr"] = reciprocal_rank(relevance_flags)

    for cutoff in cutoffs:
        results[f"hit_at_{cutoff}"] = hit_at_k(relevance_flags, cutoff)
        results[f"recall_at_{cutoff}"] = recall_at_k(
            notes,
            relevance_flags,
            k=cutoff,
            gold_relevance_count=gold_relevance_count
        )

    return results
