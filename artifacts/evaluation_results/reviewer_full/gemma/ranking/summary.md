# Experiment 5: ranking units, representations, signals, and weights

Development-selected condition: `combined_neural50_hybrid_50_answer0_temporal10`.

## Held-out note retrieval

| Benchmark | Condition | MRR@20 | Hit@5 | Hit@10 | Hit@20 | Hit@2048 tokens | Recall@2048 tokens |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| atant | body_neural100_note | 0.8929 | 0.9801 | 0.9816 | 0.9816 | 0.9816 | 0.8959 |
| atant | combined_neural100_note | 0.9027 | 0.9801 | 0.9816 | 0.9816 | 0.9816 | 0.8959 |
| atant | combined_neural50_hybrid_50_answer0_temporal10 | 0.9165 | 0.9809 | 0.9816 | 0.9816 | 0.9816 | 0.8959 |
| atant | deterministic_note | 0.9058 | 0.9816 | 0.9816 | 0.9816 | 0.9816 | 0.8959 |
| atant | separate_equal_neural100_note | 0.9029 | 0.9793 | 0.9816 | 0.9816 | 0.9816 | 0.8959 |
| atant | tags_neural100_note | 0.8697 | 0.9786 | 0.9816 | 0.9816 | 0.9816 | 0.8959 |
| locomo | body_neural100_note | 0.2564 | 0.3852 | 0.5028 | 0.6181 | 0.6820 | 0.6201 |
| locomo | combined_neural100_note | 0.3778 | 0.5342 | 0.6517 | 0.7492 | 0.7816 | 0.7303 |
| locomo | combined_neural50_hybrid_50_answer0_temporal10 | 0.5789 | 0.7592 | 0.8455 | 0.9093 | 0.9160 | 0.8705 |
| locomo | deterministic_note | 0.5362 | 0.6719 | 0.7570 | 0.8029 | 0.8108 | 0.7600 |
| locomo | separate_equal_neural100_note | 0.3174 | 0.4670 | 0.5677 | 0.6887 | 0.7212 | 0.6656 |
| locomo | tags_neural100_note | 0.1923 | 0.3046 | 0.4166 | 0.5319 | 0.6170 | 0.5646 |
| longmemeval | body_neural100_note | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.3675 |
| longmemeval | combined_neural100_note | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.3705 |
| longmemeval | combined_neural50_hybrid_50_answer0_temporal10 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.3658 |
| longmemeval | deterministic_note | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.3611 |
| longmemeval | separate_equal_neural100_note | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.3651 |
| longmemeval | tags_neural100_note | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.3666 |
| longmemeval_s_cleaned | body_neural100_note | 0.9012 | 0.9483 | 0.9759 | 0.9966 | 0.9345 | 0.2860 |
| longmemeval_s_cleaned | combined_neural100_note | 0.9233 | 0.9793 | 0.9931 | 0.9966 | 0.9552 | 0.2945 |
| longmemeval_s_cleaned | combined_neural50_hybrid_50_answer0_temporal10 | 0.9393 | 0.9759 | 0.9897 | 0.9966 | 0.9517 | 0.3220 |
| longmemeval_s_cleaned | deterministic_note | 0.9264 | 0.9483 | 0.9724 | 0.9931 | 0.9345 | 0.2722 |
| longmemeval_s_cleaned | separate_equal_neural100_note | 0.9205 | 0.9724 | 0.9897 | 0.9966 | 0.9448 | 0.2932 |
| longmemeval_s_cleaned | tags_neural100_note | 0.9176 | 0.9724 | 0.9897 | 0.9931 | 0.9586 | 0.2895 |

Session MRR is retained in `summary.csv` as a diagnostic. The headline
table ranks individual notes and packs them under a token budget.

Token budgets evaluated: 512, 1024, 2048, 4096.
