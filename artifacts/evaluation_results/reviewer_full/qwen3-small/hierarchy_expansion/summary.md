# Tag hierarchy expansion

Every condition starts from the frozen Experiment 3 filter. No final ranking is used.

| benchmark | condition | evaluable_queries | any_gold_retained | all_gold_retained | mean_gold_recall | mean_candidate_units | mean_candidate_fraction | any_gold_gained_vs_base |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| atant | descendants | 1835 | 0.9798 | 0.8327 | 0.8957 | 2.4899 | 0.3987 | 0 |
| atant | none | 1835 | 0.9798 | 0.8327 | 0.8957 | 2.4899 | 0.3987 | 0 |
| atant | parent_exact_h1 | 1835 | 0.9798 | 0.8327 | 0.8957 | 2.4959 | 0.3995 | 0 |
| atant | parent_exact_h2 | 1835 | 0.9798 | 0.8327 | 0.8957 | 2.4959 | 0.3995 | 0 |
| atant | parent_subtree_h1 | 1835 | 0.9826 | 0.8480 | 0.9056 | 2.7973 | 0.4465 | 5 |
| atant | parent_subtree_h1_cap3 | 1835 | 0.9820 | 0.8436 | 0.9026 | 2.6736 | 0.4278 | 4 |
| atant | parent_subtree_h1_if_base_le_1 | 1835 | 0.9815 | 0.8365 | 0.8988 | 2.5695 | 0.4118 | 3 |
| atant | parent_subtree_h2 | 1835 | 0.9809 | 0.8529 | 0.9099 | 3.1259 | 0.4976 | 2 |
| atant | siblings_h1 | 1835 | 0.9826 | 0.8480 | 0.9056 | 2.7924 | 0.4458 | 5 |
| locomo | descendants | 1979 | 1.0000 | 0.9995 | 0.9997 | 27.6124 | 0.9964 | 0 |
| locomo | none | 1979 | 1.0000 | 0.9995 | 0.9997 | 27.6124 | 0.9964 | 0 |
| locomo | parent_exact_h1 | 1979 | 1.0000 | 0.9995 | 0.9997 | 27.6129 | 0.9964 | 0 |
| locomo | parent_exact_h2 | 1979 | 1.0000 | 0.9995 | 0.9997 | 27.6129 | 0.9964 | 0 |
| locomo | parent_subtree_h1 | 1979 | 1.0000 | 1.0000 | 1.0000 | 27.7034 | 1.0000 | 0 |
| locomo | parent_subtree_h1_cap3 | 1979 | 1.0000 | 0.9995 | 0.9997 | 27.6160 | 0.9965 | 0 |
| locomo | parent_subtree_h1_if_base_le_1 | 1979 | 1.0000 | 0.9995 | 0.9997 | 27.6417 | 0.9973 | 0 |
| locomo | parent_subtree_h2 | 1979 | 1.0000 | 1.0000 | 1.0000 | 27.6938 | 0.9996 | 0 |
| locomo | siblings_h1 | 1979 | 1.0000 | 1.0000 | 1.0000 | 27.7034 | 1.0000 | 0 |
| longmemeval | descendants | 500 | 1.0000 | 0.9900 | 0.9956 | 1.8860 | 0.9956 | 0 |
| longmemeval | none | 500 | 1.0000 | 0.9900 | 0.9956 | 1.8860 | 0.9956 | 0 |
| longmemeval | parent_exact_h1 | 500 | 1.0000 | 0.9900 | 0.9956 | 1.8860 | 0.9956 | 0 |
| longmemeval | parent_exact_h2 | 500 | 1.0000 | 0.9900 | 0.9956 | 1.8860 | 0.9956 | 0 |
| longmemeval | parent_subtree_h1 | 500 | 1.0000 | 0.9980 | 0.9990 | 1.8940 | 0.9990 | 0 |
| longmemeval | parent_subtree_h1_cap3 | 500 | 1.0000 | 0.9960 | 0.9986 | 1.8920 | 0.9986 | 0 |
| longmemeval | parent_subtree_h1_if_base_le_1 | 500 | 1.0000 | 0.9960 | 0.9986 | 1.8920 | 0.9986 | 0 |
| longmemeval | parent_subtree_h2 | 500 | 1.0000 | 0.9980 | 0.9990 | 1.8940 | 0.9990 | 0 |
| longmemeval | siblings_h1 | 500 | 1.0000 | 0.9980 | 0.9990 | 1.8940 | 0.9990 | 0 |
| longmemeval_s_cleaned | descendants | 490 | 1.0000 | 0.9898 | 0.9955 | 37.6755 | 0.7925 | 0 |
| longmemeval_s_cleaned | none | 490 | 1.0000 | 0.9898 | 0.9955 | 37.6755 | 0.7925 | 0 |
| longmemeval_s_cleaned | parent_exact_h1 | 490 | 1.0000 | 0.9898 | 0.9955 | 37.6755 | 0.7925 | 0 |
| longmemeval_s_cleaned | parent_exact_h2 | 490 | 1.0000 | 0.9898 | 0.9955 | 37.6755 | 0.7925 | 0 |
| longmemeval_s_cleaned | parent_subtree_h1 | 490 | 1.0000 | 1.0000 | 1.0000 | 44.7490 | 0.9399 | 0 |
| longmemeval_s_cleaned | parent_subtree_h1_cap3 | 490 | 1.0000 | 0.9898 | 0.9955 | 37.9367 | 0.7980 | 0 |
| longmemeval_s_cleaned | parent_subtree_h1_if_base_le_1 | 490 | 1.0000 | 0.9898 | 0.9955 | 37.6755 | 0.7925 | 0 |
| longmemeval_s_cleaned | parent_subtree_h2 | 490 | 1.0000 | 1.0000 | 1.0000 | 46.8776 | 0.9837 | 0 |
| longmemeval_s_cleaned | siblings_h1 | 490 | 1.0000 | 1.0000 | 1.0000 | 44.7490 | 0.9399 | 0 |
