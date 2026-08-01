# TagGraph Extraction — Model Comparison (gemma vs qwen3-small vs gpt-oss)

**Dataset:** ATANT `core` split (50 stories) → 5W TagGraph memory
**Pipeline:** `src/evaluations/atant_to_taggraph.py` (NRP / Nautilus, `openai` provider, reasoning disabled)
**Output root:** `data/atant/core/tag_graph/openai/<model>/`
**Date:** 2026-06-14

All three models produced **the same number of memories (394) and batches (394)** —
chunking is deterministic per conversation turn and is *not* model-dependent.
**Every quality difference below is in the tag content, not the granularity.**

---

## 1. Quantitative summary

| Metric | gemma | **qwen3-small** | gpt-oss (reference) |
|---|---|---|---|
| Memories (`.md`) | 394 | 394 | 394 |
| Ontology lines | 1981 | **2526** | 2454 |
| Avg `#tags` / memory | 8.1 | **9.1** | 8.6 |
| `who` present | 98% | 90% | 91% |
| `when` present | 40% | **46%** | 38% |
| **`emotion` captured** | **~0%** ❌ | 2% (17 tags) | 2% |
| **`why` filled (non-`n/a`)** | 12% | **30%** | 19% |
| Distinct top-level categories (whole corpus) | **219** (most converged) | 295 | 379 (most fragmented) |
| Top categories / story | 15.6 | 19.6 | 20.4 |

> Fewer distinct top-level categories = better, because the evolving ontology is
> meant to **reuse** categories across stories. gemma converges best; gpt-oss keeps
> inventing new top-level categories.

---

## 2. Qualitative findings

### qwen3-small — highest recall + semantic depth
- **Only model that reliably captures causality/motivation** (`why` = 30%):
  `goal/celebrate_anniversary`, `reason/anxiety_management`, `goal/career_transition`,
  `goal/helping_families_in_need`. Spot-checked → these are **genuine causal/goal
  tags, not padding.** Important for "why did the user do X" retrieval queries.
- Captures an emotion taxonomy: `grief, anxiety, pride, nervous, happy, heartbroken, frustration`.
- Richest, most complete 5W; highest tag density.
- **Weakness:** a `topic/*` junk-drawer. Mostly real subjects (`topic/pet_policy`,
  `topic/kubernetes`, `topic/visa_renewal`) but a few meta-conversational acts get
  tagged as facts (`topic/name_inquiry`, `topic/company_inquiry`) — noise, but small
  (~6 occurrences).

### gemma — clean and converged, but shallow (high precision / low recall)
- Most converged ontology (219 categories — best cross-story vocabulary reuse),
  tidiest tags, near-always anchors `who` to `user` (98%).
- **Systematically drops emotion** (only 5 mentions in the whole corpus, in body text
  rather than tags) and fills `why` least often → loses affective / motivational signal.
- Lowest tag density and smallest ontology → **lowest recall**. Don't expect it to
  answer motivation-type queries.

### gpt-oss (reference baseline) — strong model, inconsistent taxonomy
- Most fragmented ontology (379 categories — worst vocabulary reuse; e.g. splits
  `salary` / `salary_range` / `role` inconsistently).
- Concrete defects observed:
  - tags the **AI assistant "Nura" as `#who:person/nura`** (false positive — Nura is
    not a real-world participant entity).
  - mislabels `cloud_infrastructure` as a `role`.
- Deep but inconsistent → **not safe to use directly as ground truth**; needs cleanup.

### Same memory, three models (story 001, job-interview turn)
```
gemma:        #who:user #who:company/google #who:person/david_chen
              #what:career/job_interview #what:role/senior_engineer
              #when:day/wednesday #where:n/a #why:n/a          ← no emotion
qwen3-small:  ... + #emotion/nervous  #what:event/job_interview
gpt-oss:      ... + #who:person/nura (← false positive) + #emotion/nervous
```

---

## 3. Verdict & recommendation

For a **memory-retrieval** use case, 5W recall (especially `why` / `emotion`) usually
matters more than ontology tidiness.

| Use case | Pick | Why |
|---|---|---|
| Primary extractor | **qwen3-small** | Highest recall, only one with reliable causal + emotion capture. Post-filter `topic/*_inquiry` to remove noise. |
| Compact / high-precision index, OK to drop emotion+why | gemma | Most converged, least noise, but lowest recall. |
| Ground truth | *not* gpt-oss as-is | Most fragmented ontology + tags the assistant as a person; needs cleanup first. |

**Recommended next step:** a post-processing pass that (a) drops `topic/*_inquiry`
meta-tags and (b) removes assistant-entity false positives (e.g. `person/nura`), then
re-measure clean tag counts per model.

---

## 4. Reproducing this analysis

```bash
# coverage + volume
cd data/atant/core/tag_graph/openai
for m in gemma qwen3-small gpt-oss; do
  echo "$m: stories=$(ls -1d $m/*/|wc -l) memories=$(find $m -name '*.md' ! -name ontology.md|wc -l)"
done

# the tag-quality script (who/what/when/emotion/why rates, categories) was run inline;
# see git history / the conversation that produced this doc.
```

Runs analyzed: `gemma`, `qwen3-small`, `gpt-oss`, all under
`data/atant/core/tag_graph/openai/`. qwen3-small ran with story-level concurrency
(`--workers`, ~2 min); gpt-oss ran sequentially (~9 h).
