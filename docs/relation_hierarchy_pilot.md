# Relation-hierarchy ingestion pilot

This development-only pilot estimates whether relation-complete extraction and
reusable ontology ancestors improve tag-only LongMemEval retrieval enough to
justify a new full Qwen ingestion before the paper deadline.

The frozen Qwen v6 corpus is the paired control. The treatment changes only the
user-extraction and concept-mapping instructions selected by
`TAGGRAPH_INGESTION_PROMPT_POLICY=relation_hierarchy_pilot_v1`. Assistant
extraction, group resolution, source rendering, provider model, generation
limits, validation, and retry behavior remain unchanged.

The 16 cases are all in the deterministic development split used by the
existing retrieval analysis. Eight cover observed tag-only failure classes;
eight seeded controls are matched by question type and had complete gold
retention under the frozen filter. Held-out test cases are not selected.

Primary paired outcomes are tag-only any-gold retention, all-gold retention,
candidate count, top-5 recall, and reciprocal rank. Guardrails are tags per
note, depth-2/depth-3 ancestor reuse, semantic faithfulness, and regressions on
the eight controls.

The provisional adoption rule is:

- recover at least two of eight hard cases;
- regress on no more than one of eight controls;
- increase mean candidate count by no more than 20 percent;
- avoid material tag-count inflation; and
- preserve exact participants, polarity, quantities, times, and conditions.

The pilot writes to separate Kubernetes, PVC, local-output, and Hugging Face
identities. It must not resume from or publish into the active role-aware-v3
corpus.

After the treatment corpus finishes, compare it with the frozen Qwen corpus:

```bash
python tools/compare_relation_hierarchy_pilot.py \
  --dataset benchmark/longmemeval/longmemeval_s_cleaned.json \
  --config deploy/nautilus/ingestion/run-config-relation-hierarchy-pilot.yaml \
  --baseline-root data/four_pass_ingestion/longmemeval/longmemeval_s_cleaned/tag_graph/openai/qwen3-small \
  --treatment-root data/relation_hierarchy_pilot_v1/longmemeval/longmemeval_s_cleaned/tag_graph/openai/qwen3-small \
  --output artifacts/evaluation_results/relation_hierarchy_pilot_v1
```

The script writes paired per-case results and a quantitative threshold summary.
Passing that threshold still requires a manual semantic review of the changed
notes and tags before adopting the prompt policy for a full corpus.

The paper-scale corpus retains the strict Pass 3 validator. Any manual
syntax-only artifact correction is disclosed separately in
[`ingestion_interventions.md`](ingestion_interventions.md) and in the
published Hugging Face dataset branch.
