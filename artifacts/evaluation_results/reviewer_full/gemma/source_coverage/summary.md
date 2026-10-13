# Gold-source and answer-presence audit

This experiment performs no retrieval or ranking.

| benchmark | split | queries | all_gold_source_ids_valid | all_valid_gold_sources_indexed | all_gold_sessions_indexed | strict_content_marker_match | normalized_content_marker_match | invalid_gold_source_id | gold_source_not_indexed | exact_marker_mismatch | semantic_review_required | no_gold_annotation |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| atant | core | 304 | — | — | — | 0.9770 | 0.9803 | 0 | 0 | 7 | 0 | 0 |
| atant | stress_round_2 | 367 | — | — | — | 0.9946 | 0.9973 | 0 | 0 | 2 | 0 | 0 |
| atant | stress_round_3 | 386 | — | — | — | 0.9922 | 1.0000 | 0 | 0 | 3 | 0 | 0 |
| atant | stress_round_4 | 380 | — | — | — | 0.9974 | 0.9974 | 0 | 0 | 1 | 0 | 0 |
| atant | stress_round_5 | 398 | — | — | — | 0.9874 | 1.0000 | 0 | 0 | 5 | 0 | 0 |
| locomo | all | 1986 | 0.9985 | 1.0000 | 1.0000 | — | — | 3 | 0 | 0 | 0 | 4 |
| longmemeval | all | 500 | 1.0000 | 1.0000 | 1.0000 | — | — | 0 | 0 | 0 | 0 | 0 |
| longmemeval_s_cleaned | all | 423 | 1.0000 | 1.0000 | 1.0000 | — | — | 0 | 0 | 0 | 0 | 0 |
