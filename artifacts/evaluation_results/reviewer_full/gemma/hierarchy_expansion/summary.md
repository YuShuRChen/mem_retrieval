# Tag hierarchy expansion

Every condition starts from the frozen Experiment 3 filter. No final ranking is used.

| benchmark | condition | evaluable_queries | any_gold_retained | all_gold_retained | mean_gold_recall | mean_candidate_units | mean_candidate_fraction | any_gold_gained_vs_base |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| atant | descendants | 1835 | 0.9826 | 0.8360 | 0.8983 | 2.5455 | 0.4079 | 0 |
| atant | none | 1835 | 0.9826 | 0.8360 | 0.8983 | 2.5455 | 0.4079 | 0 |
| atant | parent_exact_h1 | 1835 | 0.9826 | 0.8360 | 0.8983 | 2.5531 | 0.4090 | 0 |
| atant | parent_exact_h2 | 1835 | 0.9826 | 0.8360 | 0.8983 | 2.5553 | 0.4093 | 0 |
| atant | parent_subtree_h1 | 1835 | 0.9842 | 0.8420 | 0.9025 | 2.7035 | 0.4331 | 3 |
| atant | parent_subtree_h1_cap3 | 1835 | 0.9831 | 0.8387 | 0.9002 | 2.6278 | 0.4215 | 1 |
| atant | parent_subtree_h1_if_base_le_1 | 1835 | 0.9837 | 0.8376 | 0.8999 | 2.5733 | 0.4129 | 2 |
| atant | parent_subtree_h2 | 1835 | 0.9847 | 0.8556 | 0.9113 | 2.9520 | 0.4726 | 4 |
| atant | siblings_h1 | 1835 | 0.9842 | 0.8420 | 0.9025 | 2.6959 | 0.4319 | 3 |
| locomo | descendants | 1979 | 1.0000 | 1.0000 | 1.0000 | 27.6104 | 0.9963 | 0 |
| locomo | none | 1979 | 1.0000 | 1.0000 | 1.0000 | 27.6104 | 0.9963 | 0 |
| locomo | parent_exact_h1 | 1979 | 1.0000 | 1.0000 | 1.0000 | 27.6114 | 0.9963 | 0 |
| locomo | parent_exact_h2 | 1979 | 1.0000 | 1.0000 | 1.0000 | 27.6114 | 0.9963 | 0 |
| locomo | parent_subtree_h1 | 1979 | 1.0000 | 1.0000 | 1.0000 | 27.6488 | 0.9977 | 0 |
| locomo | parent_subtree_h1_cap3 | 1979 | 1.0000 | 1.0000 | 1.0000 | 27.6124 | 0.9964 | 0 |
| locomo | parent_subtree_h1_if_base_le_1 | 1979 | 1.0000 | 1.0000 | 1.0000 | 27.6357 | 0.9971 | 0 |
| locomo | parent_subtree_h2 | 1979 | 1.0000 | 1.0000 | 1.0000 | 27.6837 | 0.9993 | 0 |
| locomo | siblings_h1 | 1979 | 1.0000 | 1.0000 | 1.0000 | 27.6478 | 0.9977 | 0 |
| longmemeval | descendants | 500 | 1.0000 | 0.9920 | 0.9966 | 1.8880 | 0.9966 | 0 |
| longmemeval | none | 500 | 1.0000 | 0.9920 | 0.9966 | 1.8880 | 0.9966 | 0 |
| longmemeval | parent_exact_h1 | 500 | 1.0000 | 0.9920 | 0.9966 | 1.8880 | 0.9966 | 0 |
| longmemeval | parent_exact_h2 | 500 | 1.0000 | 0.9920 | 0.9966 | 1.8880 | 0.9966 | 0 |
| longmemeval | parent_subtree_h1 | 500 | 1.0000 | 0.9960 | 0.9986 | 1.8920 | 0.9986 | 0 |
| longmemeval | parent_subtree_h1_cap3 | 500 | 1.0000 | 0.9960 | 0.9986 | 1.8920 | 0.9986 | 0 |
| longmemeval | parent_subtree_h1_if_base_le_1 | 500 | 1.0000 | 0.9960 | 0.9986 | 1.8920 | 0.9986 | 0 |
| longmemeval | parent_subtree_h2 | 500 | 1.0000 | 1.0000 | 1.0000 | 1.8960 | 1.0000 | 0 |
| longmemeval | siblings_h1 | 500 | 1.0000 | 0.9960 | 0.9986 | 1.8920 | 0.9986 | 0 |
| longmemeval_s_cleaned | descendants | 423 | 1.0000 | 0.9929 | 0.9972 | 36.7281 | 0.7733 | 0 |
| longmemeval_s_cleaned | none | 423 | 1.0000 | 0.9929 | 0.9972 | 36.7281 | 0.7733 | 0 |
| longmemeval_s_cleaned | parent_exact_h1 | 423 | 1.0000 | 0.9929 | 0.9972 | 36.7281 | 0.7733 | 0 |
| longmemeval_s_cleaned | parent_exact_h2 | 423 | 1.0000 | 0.9929 | 0.9972 | 36.7281 | 0.7733 | 0 |
| longmemeval_s_cleaned | parent_subtree_h1 | 423 | 1.0000 | 0.9953 | 0.9983 | 40.6950 | 0.8565 | 0 |
| longmemeval_s_cleaned | parent_subtree_h1_cap3 | 423 | 1.0000 | 0.9929 | 0.9972 | 36.8534 | 0.7760 | 0 |
| longmemeval_s_cleaned | parent_subtree_h1_if_base_le_1 | 423 | 1.0000 | 0.9929 | 0.9972 | 36.7281 | 0.7733 | 0 |
| longmemeval_s_cleaned | parent_subtree_h2 | 423 | 1.0000 | 1.0000 | 1.0000 | 44.9409 | 0.9442 | 0 |
| longmemeval_s_cleaned | siblings_h1 | 423 | 1.0000 | 0.9953 | 0.9983 | 40.6950 | 0.8565 | 0 |
