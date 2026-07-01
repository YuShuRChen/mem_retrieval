"""Dense (embedding) scorer for TagGraph notes.

Embeds each note's content + the query with the SAME embedding model used by
the openclaw notes bench (nomic-embed-text-v1.5 via LM Studio), then ranks
notes by cosine similarity. The embedder is injected so the ranking logic is
unit-testable without a network.
"""
from typing import Callable, Dict, List

import numpy as np

Embedder = Callable[[List[str]], List[List[float]]]


class DenseScorer:
    def __init__(self, embed_fn: Embedder):
        self._embed = embed_fn
        self._paths: List[str] = []
        self._mat: np.ndarray = np.zeros((0, 0))

    def index(self, notes: Dict[str, str]) -> None:
        """notes: {note_path: note_content}. Embeds once; call per case."""
        self._paths = list(notes.keys())
        if not self._paths:
            self._mat = np.zeros((0, 0))
            return
        vecs = self._embed([notes[p] for p in self._paths])
        self._mat = _normalize(np.asarray(vecs, dtype=np.float32))

    def rank(self, query: str) -> List[str]:
        if not self._paths:
            return []
        q = _normalize(np.asarray(self._embed([query]), dtype=np.float32))[0]
        sims = self._mat @ q  # cosine (rows already unit-normalized)
        order = np.argsort(-sims)  # descending
        return [self._paths[i] for i in order]


def _normalize(mat: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(mat, axis=-1, keepdims=True)
    norms[norms == 0] = 1.0
    with np.errstate(invalid='ignore', divide='ignore'):
        result = mat / norms
    np.nan_to_num(result, nan=0.0, posinf=0.0, neginf=0.0, copy=False)
    return result


def make_lmstudio_embedder(
    model: str,
    base_url: str = "http://localhost:1234/v1",
    api_key: str = "lm-studio",
    batch: int = 64,
) -> Embedder:
    from openai import OpenAI

    client = OpenAI(base_url=base_url, api_key=api_key)

    def embed(texts: List[str]) -> List[List[float]]:
        out: List[List[float]] = []
        for i in range(0, len(texts), batch):
            resp = client.embeddings.create(model=model, input=texts[i:i + batch])
            out.extend(d.embedding for d in resp.data)
        return out

    return embed
