# Query-to-tag matching

Morphological normalization is fixed. No note-body matching or ranking is used.

| benchmark | split | strategy | tag_budget | evaluable_queries | any_gold_reached | all_gold_reached | mean_gold_recall | mean_candidate_units | p95_candidate_units | mean_removed_fraction |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| atant | core | full_path | 100000 | 304 | 0.9342 | 0.8289 | 0.8823 | 3.1974 | 6.0000 | 0.5929 |
| atant | core | mixed_levels | 100000 | 304 | 0.9342 | 0.8289 | 0.8823 | 3.1974 | 6.0000 | 0.5929 |
| atant | core | wordnet_specificity | 100000 | 304 | 0.9441 | 0.8322 | 0.8883 | 3.3355 | 6.0000 | 0.5760 |
| atant | stress_round_2 | full_path | 100000 | 367 | 0.8093 | 0.7193 | 0.7598 | 2.1144 | 5.0000 | 0.6910 |
| atant | stress_round_2 | mixed_levels | 100000 | 367 | 0.8093 | 0.7193 | 0.7598 | 2.1144 | 5.0000 | 0.6910 |
| atant | stress_round_2 | wordnet_specificity | 100000 | 367 | 0.8256 | 0.7330 | 0.7759 | 2.2561 | 5.0000 | 0.6705 |
| atant | stress_round_3 | full_path | 100000 | 386 | 0.7824 | 0.6425 | 0.6990 | 1.7280 | 5.0000 | 0.7250 |
| atant | stress_round_3 | mixed_levels | 100000 | 386 | 0.7824 | 0.6425 | 0.6990 | 1.7280 | 5.0000 | 0.7250 |
| atant | stress_round_3 | wordnet_specificity | 100000 | 386 | 0.7953 | 0.6580 | 0.7148 | 1.8808 | 5.0000 | 0.7010 |
| atant | stress_round_4 | full_path | 100000 | 380 | 0.7974 | 0.7000 | 0.7407 | 1.4211 | 4.0000 | 0.7261 |
| atant | stress_round_4 | mixed_levels | 100000 | 380 | 0.7974 | 0.7000 | 0.7407 | 1.4211 | 4.0000 | 0.7261 |
| atant | stress_round_4 | wordnet_specificity | 100000 | 380 | 0.8395 | 0.7368 | 0.7808 | 1.6316 | 4.0000 | 0.6879 |
| atant | stress_round_5 | full_path | 100000 | 398 | 0.7814 | 0.6784 | 0.7215 | 1.3518 | 3.0000 | 0.7283 |
| atant | stress_round_5 | mixed_levels | 100000 | 398 | 0.7814 | 0.6784 | 0.7215 | 1.3518 | 3.0000 | 0.7283 |
| atant | stress_round_5 | wordnet_specificity | 100000 | 398 | 0.8266 | 0.7085 | 0.7588 | 1.5729 | 4.0000 | 0.6833 |
| locomo | all | full_path | 100000 | 1979 | 1.0000 | 1.0000 | 1.0000 | 27.5493 | 32.0000 | 0.0062 |
| locomo | all | mixed_levels | 100000 | 1979 | 1.0000 | 1.0000 | 1.0000 | 27.5493 | 32.0000 | 0.0062 |
| locomo | all | wordnet_specificity | 100000 | 1979 | 1.0000 | 1.0000 | 1.0000 | 27.5639 | 32.0000 | 0.0056 |
| longmemeval | all | full_path | 100000 | 500 | 0.9780 | 0.9480 | 0.9649 | 1.8340 | 4.0000 | 0.0351 |
| longmemeval | all | mixed_levels | 100000 | 500 | 0.9780 | 0.9480 | 0.9649 | 1.8340 | 4.0000 | 0.0351 |
| longmemeval | all | wordnet_specificity | 100000 | 500 | 0.9900 | 0.9700 | 0.9817 | 1.8620 | 4.0000 | 0.0183 |
| longmemeval_s_cleaned | all | full_path | 100000 | 423 | 0.9858 | 0.9504 | 0.9713 | 13.4326 | 26.9000 | 0.7163 |
| longmemeval_s_cleaned | all | mixed_levels | 100000 | 423 | 0.9858 | 0.9504 | 0.9713 | 13.4326 | 26.9000 | 0.7163 |
| longmemeval_s_cleaned | all | wordnet_specificity | 100000 | 423 | 0.9953 | 0.9716 | 0.9864 | 20.4279 | 36.0000 | 0.5689 |
