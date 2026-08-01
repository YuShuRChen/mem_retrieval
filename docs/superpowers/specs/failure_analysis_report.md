# Memory Retrieval Failure Analysis Report

This report provides a multi-dimensional diagnostic analysis of the failure cases in the **LongMemEval** and **ATANT** retrieval benchmarks.

> [!NOTE]
> A case is included in this failure subset if **at least one** of the 4 retrieval configurations on **at least one** of the 3 LLM ingestion datasets (Gemma, GPT-OSS, Qwen3-Small) failed to retrieve the correct note (`Recall@5 == 0.0`).

## 1. Diagnostics Matrix of Retrieval Failures

The failure subset contains **658** cases. Below is the consolidated diagnostics breakdown:

| Category | Description | $N_{\text{LongMem}}$ | $N_{\text{ATANT}}$ | Gemma (Tagged / Succeeded) | GPT-OSS (Tagged / Succeeded) | Qwen3 (Tagged / Succeeded) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Cat 1** | Complete Ingestion Failure | `398` | `212` | `0.0% / 0.0%` | `0.0% / 0.0%` | `0.0% / 0.0%` |
| **Cat 2** | Ingestion Discrepancy | `0` | `41` | `43.9% / 100.0%` | `36.6% / 100.0%` | `53.7% / 100.0%` |
| **Cat 3** | Complete Retrieval Failure | `0` | `0` | `—` | `—` | `—` |
| **Cat 4** | Partial Retrieval Success | `0` | `7` | `100.0% / 85.7%` | `100.0% / 100.0%` | `100.0% / 100.0%` |

## 2. Category Diagnostics & Examples

### Category 1: Complete Ingestion Failure (No helpful tags extracted)
In these cases, the LLM failed to attach any query-matched tags to the gold note during the database ingestion phase. As a result, the retrieval engine must rely entirely on the content-overlap fallback path.

> [!IMPORTANT]
> **Root Cause**: The ingestion LLM failed to extract specific topic keywords (e.g., missing `#what:possession/laptop` when discussing laptop batteries) or paraphrase mismatches. Prompt engineering of the ingestion-side LLM is required to make extraction more comprehensive.

#### Example Case: `e47becba` (Dataset: `longmem_s_cleaned`)
* **Question**: *What degree did I graduate with?*
* **Gemma Tags on Gold File**: `[]`
* **Gemma Query-Matched Tags**: `[]`
* **Retrieval Success**: None

### Category 2: Ingestion Discrepancy (Partial Ingestion Success)
Some LLMs successfully extracted a helpful tag, but others did not. This demonstrates a clear discrepancy in LLM capability at ingestion time.

#### Example Case: `1_q1` (Dataset: `atant_core`)
* **Question**: *What company did I interview at?*
  * **GEMMA**: Has Helpful Tag = `False` (Helpful tags: `[]`)
  * **GPT-OSS**: Has Helpful Tag = `True` (Helpful tags: `['career/interview']`)
  * **QWEN3-SMALL**: Has Helpful Tag = `False` (Helpful tags: `[]`)

### Category 3: Complete Retrieval Failure (Helpful tags present, all runs failed)
All three LLMs extracted a helpful tag, but every single one of the 12 retrieval combinations failed to retrieve the correct session in the Top 5. This highlights a limitation in the retrieval logic itself.

> [!WARNING]
> **Root Cause**: This usually happens when the helpful tag is highly generic or sibling tags accumulate massive score points, drowning out the correct file. In RWR, chronological or topic similarity links may dilute the probability mass across adjacent notes.

### Category 4: Partial Retrieval Success (Config Discrepancy)
Helpful tags are present on all three LLMs' gold files, and retrieval succeeded for some configurations but failed for others. This is the category we targeted with our TF-IDF and Adaptive Graph upgrades.

#### Example Case: `12_q2` (Dataset: `atant_core`)
* **Question**: *How many raised beds did I build and what size are they?*
* **Config Recall@5 Scores (Gemma)**:
  * `tag_graph_basic`: `1.0`
  * `tag_graph_stopwords`: `1.0`
  * `tag_graph_tfidf`: `1.0`
  * `adaptive_graph`: `0.0`

## 3. Actionable Insights & Next Steps

1. **Ingestion-Side Robustness (Category 1 & 2)**:
   * Almost all failures (**98.9%**) are due to ingestion LLM extraction limits (Category 1 and 2). To fix this, we should enhance the ingestion prompt templates to force-extract sub-topics or synonyms of key concepts, or use a multi-agent validation loop during write-path ingestion.
2. **Heuristic Score Dilution (Category 3)**:
   * In complete retrieval failure cases, sibling tags under a parent category (e.g. many files sharing `#what/activity/commute`) diffuse the RWR probability mass or additively drown out direct single-tag matches in `TagGraph`. Tuning RWR teleportation variables or penalizing generic parent categories can resolve this.
