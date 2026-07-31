"""Unified entry point.

Reads ``config.json`` (or a path passed in) and returns a :class:`Base`-shaped
backend instance. Backends routed through here:

- ``tag_graph``  -> :class:`src.methods.tag_graph.graph.TagGraph`
- ``openclaw``   -> :class:`src.methods.openclaw.graph.OpenClaw` (stub; remember/query NotImplemented)
- ``a_mem_sys``  -> TODO: rename ``src/methods/A-mem-sys`` -> ``a_mem_sys``,
                    install sentence-transformers/chromadb/rank-bm25/scikit-learn,
                    and write an adapter around ``AgenticMemorySystem``.
"""
import argparse
import json
from pathlib import Path
from typing import Optional, Sequence, Union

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

    if backend_name == "openclaw":
        from src.methods.openclaw.graph import OpenClaw
        return OpenClaw(storage_dir=storage_dir, llm=None)

    if backend_name == "a_mem_sys":
        raise NotImplementedError(
            "a_mem_sys backend not wired yet. "
            "Rename src/methods/A-mem-sys -> a_mem_sys, "
            "install sentence-transformers/chromadb/rank-bm25/scikit-learn, "
            "and add an adapter around AgenticMemorySystem."
        )

    raise ValueError(f"Unknown backend: {backend_name!r}")


def main(args_list: Optional[Sequence[str]] = None) -> None:
    """Load and report the backend selected by a configuration file."""

    parser = argparse.ArgumentParser(
        description="Load the configured memory-retrieval backend."
    )
    parser.add_argument(
        "--config",
        default=None,
        help="Path to config JSON (defaults to the repository config.json)",
    )
    args = parser.parse_args(args_list)

    backend = get_backend(args.config)
    print(f"Loaded backend: {type(backend).__name__}")
    print(f"Storage dir   : {backend.storage_dir}")


if __name__ == "__main__":
    main()
