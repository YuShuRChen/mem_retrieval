# Compatibility Manifest

This manifest documents the retained legacy entry points, compatibility wrappers, and legacy features to support backward compatibility and experimental reproducibility.

| Legacy API                   | Canonical replacement                         | Status                | Description                                                                 |
| ---------------------------- | --------------------------------------------- | --------------------- | --------------------------------------------------------------------------- |
| `longmemeval_to_taggraph.py` | `ingest_benchmark.py --benchmark longmemeval` | Compatibility wrapper | Thin compatibility script delegating to the unified ingestion CLI runtime. |
| `atant_to_taggraph.py`       | `ingest_benchmark.py --benchmark atant`       | Compatibility wrapper | Thin compatibility script delegating to the unified ingestion CLI runtime. |
| `offline_eval.py`            | `evaluate_benchmark.py`                       | Compatibility wrapper | Thin compatibility script delegating to the unified evaluation CLI main.   |
| Legacy ATANT single-pass     | ATANT four-pass mode                          | Reproducibility only  | Single-pass prompt extractors retained for matching baseline paper results. |

## Removal Policy
No specific versioning or removal dates are set at this time. Legacy compatibility layers will be maintained until the next major release of the benchmark architecture.
