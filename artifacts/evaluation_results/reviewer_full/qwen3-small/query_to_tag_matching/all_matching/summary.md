# Query-to-tag matching

Morphological normalization is fixed. No note-body matching or ranking is used.

| benchmark | split | strategy | tag_budget | evaluable_queries | any_gold_reached | all_gold_reached | mean_gold_recall | any_exact_evidence_note_reachable | all_exact_evidence_notes_reachable | mean_exact_evidence_note_recall | mean_candidate_units | p95_candidate_units | mean_removed_fraction |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| atant | core | full_path | 100000 | 304 | 0.9408 | 0.8421 | 0.8935 | 0.9408 | 0.8421 | 0.8935 | 3.4474 | 7.0000 | 0.5605 |
| atant | core | mixed_levels | 100000 | 304 | 0.9408 | 0.8421 | 0.8935 | 0.9408 | 0.8421 | 0.8935 | 3.4474 | 7.0000 | 0.5605 |
| atant | core | wordnet_specificity | 100000 | 304 | 0.9507 | 0.8454 | 0.8993 | 0.9507 | 0.8454 | 0.8993 | 3.6020 | 7.0000 | 0.5415 |
| atant | stress_round_2 | full_path | 100000 | 367 | 0.8501 | 0.7493 | 0.7930 | 0.8501 | 0.7493 | 0.7930 | 2.1199 | 5.0000 | 0.6896 |
| atant | stress_round_2 | mixed_levels | 100000 | 367 | 0.8501 | 0.7493 | 0.7930 | 0.8501 | 0.7493 | 0.7930 | 2.1199 | 5.0000 | 0.6896 |
| atant | stress_round_2 | wordnet_specificity | 100000 | 367 | 0.8665 | 0.7602 | 0.8087 | 0.8665 | 0.7602 | 0.8087 | 2.2616 | 5.0000 | 0.6691 |
| atant | stress_round_3 | full_path | 100000 | 386 | 0.8497 | 0.6658 | 0.7379 | 0.8497 | 0.6658 | 0.7379 | 1.7565 | 5.0000 | 0.7214 |
| atant | stress_round_3 | mixed_levels | 100000 | 386 | 0.8497 | 0.6658 | 0.7379 | 0.8497 | 0.6658 | 0.7379 | 1.7565 | 5.0000 | 0.7214 |
| atant | stress_round_3 | wordnet_specificity | 100000 | 386 | 0.8705 | 0.6865 | 0.7607 | 0.8705 | 0.6865 | 0.7607 | 1.9197 | 5.0000 | 0.6956 |
| atant | stress_round_4 | full_path | 100000 | 380 | 0.8500 | 0.7368 | 0.7793 | 0.8500 | 0.7368 | 0.7793 | 1.5053 | 4.0000 | 0.7098 |
| atant | stress_round_4 | mixed_levels | 100000 | 380 | 0.8500 | 0.7368 | 0.7793 | 0.8500 | 0.7368 | 0.7793 | 1.5053 | 4.0000 | 0.7098 |
| atant | stress_round_4 | wordnet_specificity | 100000 | 380 | 0.8789 | 0.7579 | 0.8036 | 0.8789 | 0.7579 | 0.8036 | 1.6368 | 4.0000 | 0.6865 |
| atant | stress_round_5 | full_path | 100000 | 398 | 0.8392 | 0.7085 | 0.7632 | 0.8392 | 0.7085 | 0.7632 | 1.4447 | 3.0000 | 0.7097 |
| atant | stress_round_5 | mixed_levels | 100000 | 398 | 0.8392 | 0.7085 | 0.7632 | 0.8392 | 0.7085 | 0.7632 | 1.4447 | 3.0000 | 0.7097 |
| atant | stress_round_5 | wordnet_specificity | 100000 | 398 | 0.8618 | 0.7236 | 0.7839 | 0.8618 | 0.7236 | 0.7839 | 1.6206 | 4.0000 | 0.6743 |
| locomo | all | full_path | 100000 | 1979 | 1.0000 | 0.9995 | 0.9997 | 1.0000 | 0.9995 | 0.9997 | 27.5786 | 32.0000 | 0.0053 |
| locomo | all | mixed_levels | 100000 | 1979 | 1.0000 | 0.9995 | 0.9997 | 1.0000 | 0.9995 | 0.9997 | 27.5786 | 32.0000 | 0.0053 |
| locomo | all | wordnet_specificity | 100000 | 1979 | 1.0000 | 0.9995 | 0.9997 | 1.0000 | 0.9995 | 0.9997 | 27.5937 | 32.0000 | 0.0045 |
| longmemeval | all | full_path | 100000 | 479 | 0.9833 | 0.9666 | 0.9760 | 0.9833 | 0.9666 | 0.9763 | 1.8434 | 4.0000 | 0.0277 |
| longmemeval | all | mixed_levels | 100000 | 479 | 0.9833 | 0.9666 | 0.9760 | 0.9833 | 0.9666 | 0.9763 | 1.8434 | 4.0000 | 0.0277 |
| longmemeval | all | wordnet_specificity | 100000 | 479 | 0.9937 | 0.9854 | 0.9901 | 0.9937 | 0.9854 | 0.9901 | 1.8706 | 4.0000 | 0.0126 |
| longmemeval_s_cleaned | all | full_path | 100000 | 470 | 0.9872 | 0.9745 | 0.9810 | 0.9872 | 0.9745 | 0.9814 | 17.9170 | 32.0000 | 0.6223 |
| longmemeval_s_cleaned | all | mixed_levels | 100000 | 470 | 0.9872 | 0.9745 | 0.9810 | 0.9872 | 0.9745 | 0.9814 | 17.9170 | 32.0000 | 0.6223 |
| longmemeval_s_cleaned | all | wordnet_specificity | 100000 | 470 | 0.9936 | 0.9851 | 0.9899 | 0.9936 | 0.9851 | 0.9899 | 26.6468 | 42.0000 | 0.4388 |
