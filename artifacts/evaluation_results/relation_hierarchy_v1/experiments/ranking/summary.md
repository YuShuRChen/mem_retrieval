# Experiment 5: ranking units, representations, signals, and weights

Development-selected condition: `combined_neural50_hybrid_50`.

## Held-out note retrieval

| Benchmark | Condition | MRR@20 | Hit@5 | Hit@10 | Hit@20 | Hit@2048 tokens | Recall@2048 tokens |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| atant | body_neural100_note | 0.8884 | 0.9778 | 0.9793 | 0.9793 | 0.9793 | 0.8939 |
| atant | combined_neural100_note | 0.8963 | 0.9770 | 0.9793 | 0.9793 | 0.9793 | 0.8939 |
| atant | combined_neural50_hybrid_50 | 0.9116 | 0.9786 | 0.9793 | 0.9793 | 0.9793 | 0.8939 |
| atant | deterministic_note | 0.9027 | 0.9786 | 0.9793 | 0.9793 | 0.9793 | 0.8939 |
| atant | separate_equal_neural100_note | 0.8965 | 0.9786 | 0.9793 | 0.9793 | 0.9793 | 0.8939 |
| atant | tags_neural100_note | 0.8634 | 0.9755 | 0.9793 | 0.9793 | 0.9793 | 0.8939 |
| locomo | body_neural100_note | 0.2564 | 0.3852 | 0.5028 | 0.6181 | 0.6573 | 0.5934 |
| locomo | combined_neural100_note | 0.3641 | 0.5162 | 0.6361 | 0.7413 | 0.7492 | 0.6940 |
| locomo | combined_neural50_hybrid_50 | 0.5481 | 0.7458 | 0.8354 | 0.8914 | 0.8891 | 0.8423 |
| locomo | deterministic_note | 0.5205 | 0.6439 | 0.7312 | 0.8007 | 0.7895 | 0.7385 |
| locomo | separate_equal_neural100_note | 0.2964 | 0.4390 | 0.5711 | 0.6708 | 0.7055 | 0.6474 |
| locomo | tags_neural100_note | 0.2053 | 0.3046 | 0.4367 | 0.5554 | 0.5980 | 0.5394 |
| longmemeval | body_neural100_note | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.3416 |
| longmemeval | combined_neural100_note | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.3487 |
| longmemeval | combined_neural50_hybrid_50 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.3451 |
| longmemeval | deterministic_note | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.3384 |
| longmemeval | separate_equal_neural100_note | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.3411 |
| longmemeval | tags_neural100_note | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.3401 |
| longmemeval_s_cleaned | body_neural100_note | 0.8972 | 0.9458 | 0.9759 | 0.9940 | 0.9277 | 0.2679 |
| longmemeval_s_cleaned | combined_neural100_note | 0.9005 | 0.9699 | 0.9940 | 0.9970 | 0.9488 | 0.2706 |
| longmemeval_s_cleaned | combined_neural50_hybrid_50 | 0.9391 | 0.9759 | 0.9940 | 0.9970 | 0.9518 | 0.3041 |
| longmemeval_s_cleaned | deterministic_note | 0.9209 | 0.9488 | 0.9699 | 0.9880 | 0.9307 | 0.2534 |
| longmemeval_s_cleaned | separate_equal_neural100_note | 0.9012 | 0.9759 | 0.9849 | 0.9970 | 0.9337 | 0.2719 |
| longmemeval_s_cleaned | tags_neural100_note | 0.9022 | 0.9789 | 0.9910 | 0.9970 | 0.9277 | 0.2593 |

Session MRR is retained in `summary.csv` as a diagnostic. The headline
table ranks individual notes and packs them under a token budget.

Token budgets evaluated: 512, 1024, 2048, 4096.
