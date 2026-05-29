"""Vendored OpenClaw graph-memory core (python-service generation).

Self-contained so run_experiment/runner can drive the graph_memory backend
in-process. Kept separate from src/methods/tag_graph, which is a divergent
generation with an incompatible canonical/retrieve API.
"""
