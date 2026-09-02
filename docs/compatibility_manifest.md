# Compatibility Manifest

This manifest documents the retained legacy entry points, compatibility wrappers, and legacy features to support backward compatibility and experimental reproducibility.

| Legacy API                   | Canonical replacement                         | Status                | Description                                                                 |
| ---------------------------- | --------------------------------------------- | --------------------- | --------------------------------------------------------------------------- |
| `offline_eval.py`            | `evaluate_benchmark.py`                       | Compatibility wrapper | Thin compatibility script delegating to the unified evaluation CLI main.   |

Deprecated ingestion commands, helper imports, and the legacy ATANT
single-pass implementation are intentionally absent from this branch. Use
`ingest_benchmark.py` with the benchmark selector instead.

## Removal Policy
No specific versioning or removal dates are set at this time. Legacy compatibility layers will be maintained until the next major release of the benchmark architecture.
