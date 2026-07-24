"""Inspect benchmark ingestion outputs for structural extraction issues."""

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Set, Tuple

# Regex matching tag pattern in notes: #category:tag/path
NOTE_TAG_RE = re.compile(
    r"#(who|what|when|where|why|extra):([a-zA-Z0-9_.-]+(?:/[a-zA-Z0-9_.-]+){1,3})"
)


@dataclass(frozen=True)
class TagDiagnostics:
    pct_depth_ge_2: float
    avg_depth: float
    flat_tags_count: int
    extraction_failures_count: int
    num_top_level_parents: int


def tag_depth(tag: str) -> int:
    """Calculate the depth of a tag path."""
    parts = [part for part in tag.strip("/").split("/") if part]
    return len(parts)


def is_system_tag(tag: str) -> bool:
    """Check if the tag is a system marker."""
    return tag.startswith("system/")


def collect_note_tags(case_dir: Path) -> Tuple[list[str], int]:
    """Scan markdown note files and collect matching tags and extraction failure counts."""
    note_tags: Set[str] = set()
    extraction_failures_count = 0
    
    if not case_dir.exists():
        return [], 0
        
    for note_path in case_dir.glob("*.md"):
        if note_path.name == "ontology.md":
            continue
        try:
            content = note_path.read_text(encoding="utf-8")
            if "system/extraction_failed" in content:
                extraction_failures_count += 1
                
            for category, tag in NOTE_TAG_RE.findall(content):
                # Apply extraction exclusion rules matching production exactly
                if (
                    tag != "n/a"
                    and tag.lower() != "me"
                    and tag not in ("system/extraction_failed", "system/no_memory_worthy_content")
                ):
                    note_tags.add(tag)
        except Exception:
            pass
            
    return sorted(list(note_tags)), extraction_failures_count


def get_ontology_roots_count(case_dir: Path) -> int:
    """Load the ontology file and count the number of top-level parents (roots)."""
    onto_path = case_dir / "ontology.md"
    if not onto_path.exists():
        return 0
    try:
        from src.methods.tag_graph.ontology import parse_ontology
        graph = parse_ontology(onto_path.read_text(encoding="utf-8"))
        roots = [node for node, indegree in graph.in_degree() if indegree == 0]
        return len(roots)
    except Exception:
        return 0


def analyze_tags(
    tags: Iterable[str],
    *,
    extraction_failures_count: int = 0,
    num_top_level_parents: int = 0,
) -> TagDiagnostics:
    """Calculate tag depth statistics over a collection of tags."""
    unique_tags = set(tags)
    total_tags_count = 0
    hierarchical_tags_count = 0
    total_depth_sum = 0
    flat_tags_count = 0
    
    for tag in unique_tags:
        total_tags_count += 1
        parts = [part for part in tag.strip("/").split("/") if part]
        depth = len(parts)
        total_depth_sum += depth
        if depth >= 2:
            hierarchical_tags_count += 1
        else:
            flat_tags_count += 1
            
    pct_depth_ge_2 = (hierarchical_tags_count / total_tags_count * 100) if total_tags_count > 0 else 0.0
    avg_depth = (total_depth_sum / total_tags_count) if total_tags_count > 0 else 0.0
    
    return TagDiagnostics(
        pct_depth_ge_2=pct_depth_ge_2,
        avg_depth=avg_depth,
        flat_tags_count=flat_tags_count,
        extraction_failures_count=extraction_failures_count,
        num_top_level_parents=num_level if (num_level := num_top_level_parents) else 0
    )


def analyze_case_directory(case_dir: Path) -> TagDiagnostics:
    """Analyze all notes and ontology within a case directory to produce diagnostics."""
    tags, ext_fails = collect_note_tags(case_dir)
    roots_count = get_ontology_roots_count(case_dir)
    return analyze_tags(tags, extraction_failures_count=ext_fails, num_top_level_parents=roots_count)
"""Inspect benchmark ingestion outputs for structural extraction issues."""
