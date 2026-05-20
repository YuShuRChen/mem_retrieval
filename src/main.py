"""Unified entry point.

Reads ``config.json`` (or a path passed in) and returns a :class:`Base`-shaped
backend instance. Three backends are routed through here:

- ``tag_graph``         -> :class:`src.methods.tag_graph.graph.TagGraph`
- ``openclaw_original`` -> :class:`src.methods.openclaw_original.graph.OpenClawTagGraph`
- ``a_mem_sys``         -> TODO: rename ``src/methods/A-mem-sys`` -> ``a_mem_sys``,
                          install sentence-transformers/chromadb/rank-bm25/scikit-learn,
                          and write an adapter around ``AgenticMemorySystem``.
"""
import json
from pathlib import Path
from typing import Optional, Union

from src.methods.base import Base

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIG_DEFAULT_PATH = PROJECT_ROOT / "config.json"


def get_backend(config_path: Optional[Union[str, Path]] = None) -> Base:
    cfg_path = Path(config_path) if config_path else CONFIG_DEFAULT_PATH
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))

    backend_name = cfg["backend"]
    storage_dir = Path(cfg["storage_dir"])
    if not storage_dir.is_absolute():
        storage_dir = (PROJECT_ROOT / storage_dir).resolve()

    if backend_name == "tag_graph":
        from src.methods.tag_graph.graph import TagGraph
        return TagGraph(storage_dir=storage_dir, llm=None)

    if backend_name == "openclaw_original":
        from src.methods.openclaw_original.graph import OpenClawTagGraph
        return OpenClawTagGraph(storage_dir=storage_dir, llm=None)

    if backend_name == "a_mem_sys":
        raise NotImplementedError(
            "a_mem_sys backend not wired yet. "
            "Rename src/methods/A-mem-sys -> a_mem_sys, "
            "install sentence-transformers/chromadb/rank-bm25/scikit-learn, "
            "and add an adapter around AgenticMemorySystem."
        )

    raise ValueError(f"Unknown backend: {backend_name!r}")


if __name__ == "__main__":
    backend = get_backend()
    print(f"Loaded backend: {type(backend).__name__}")
    print(f"Storage dir   : {backend.storage_dir}")
