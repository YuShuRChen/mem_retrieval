# openclaw 相關實驗紀錄（截至 2026-07-06）

彙整 2026-06-30 起所有以 openclaw（dense chunk retrieval）為對照系統的實驗：
設定、時間線、完整數字、決策、與機制診斷。
設計文件：`2026-06-30-openclaw-vs-taggraph-controlled-retrieval-design.md`（同目錄）。

## 1. 實驗設定

- **openclaw**：外部 repo `~/openclaw-memory-bench`，dense chunk retrieval，
  embedding = nomic-embed-text-v1.5 via LM Studio（與我們 `dense.py` 同一顆）。
- **兩種模式**（bench 開關 `BENCH_MODE=native|notes`）：
  - **native**：直接檢索 raw session chunks（openclaw 原生用法）。
  - **notes**：檢索我們的 5W notes——與 TagGraph 讀同一批 notes，構成受控比較
    （唯一變因 = 檢索演算法）。
- **bench 檔**：`openclaw-src/bench/longmemeval-notes.ts`、`openclaw-src/bench/atant.ts`。
- **計分協定**：LongMemEval 用 session-level recall@1/3/5 + MRR（depth=40 →
  note→session 映射 → de-dup → slice to k，兩引擎定義一致）；
  ATANT 無 gold session 標籤，用 content-match MRR（strict=全部 expected 字串命中）。
- **我方引擎**：`references/evaluations/offline_eval.py --retrieval {lexical,dense}`，
  dense scorer 在 `src/methods/tag_graph/dense.py`。

## 2. 時間線

### 2026-06-30 — H2 受控比較（openclaw-notes vs TagGraph lexical）
同一批 gpt-oss 5W notes 上：**openclaw r@5 82.5 vs TagGraph lexical 41.8**。
H2 confirmed：差距來自檢索演算法（dense vs lexical），不是 notes 品質。
公平性驗證與細節：`wiki/longmemeval-openclaw-vs-taggraph-same-notes.md`。

### 2026-06-30 深夜 → 07-01 — dense / hybrid 過夜網格（我方 offline_eval）
dense、hybrid（RRF）、lexical × 3 extraction，N=500
（log：`eval/results/openclaw_notes/overnight_summary.txt`）：

| retrieval | extraction | N | r@1 | r@5 | MRR |
|---|---|---|---|---|---|
| dense | gpt-oss | 500 | .478 | **.797** | .797 |
| dense | qwen3-small | 500 | .518 | **.846** | .850 |
| dense | gemma | 39 | .641 | .718 | .679 |
| dense | oracle(gpt-oss) | 500 | .644 | .999 | 1.000 |
| hybrid(RRF) | gpt-oss | 500 | .406 | .744 | .733 |
| hybrid(RRF) | qwen3-small | 500 | .402 | .787 | .745 |
| lexical(d40) | gpt-oss | 500 | .121 | .418 | .345 |
| lexical(d40) | qwen3-small | 500 | .091 | .389 | .321 |

**結論**：hybrid 在大 N 上全題型全指標輸純 dense → RRF 程式碼移除。
**決策（2026-07-01 定案）**：檢索基底 = 純 dense；要加東西加在 dense 下游
（rerank），不是旁邊（fuse）。gemma 例外（弱 extraction 時 lexical 才加分）。
比較表：`wiki/dense-vs-hybrid-retrieval-2026-07-01.md`。

### 2026-07-01 — paired bootstrap（dense vs openclaw-notes，gpt-oss，10k resamples）
- knowledge-update / preference 的「贏」**皆不顯著**（p≈0.7）→ 論文只能寫「統計打平」。
- openclaw 顯著勝：temporal（三指標 p≤0.001）、multi-session r@5、overall r@5/MRR。
- **機制發現**：single-session-assistant per-question diff 全為 0（CI 零寬）——
  兩引擎每題命中/失誤完全相同 → 該題型是 notes 的**表徵上限**，
  直接支持 assistant-extraction claim。
- 工具：`references/evaluations/paired_bootstrap.py`。

### 2026-07-01 深夜 → 07-02 — openclaw 過夜佇列（22/22 成功，零失敗）
四組：①openclaw-notes × oracle gpt-oss；②openclaw-native × oracle；
③ATANT native × 5 splits；④ATANT notes × 3 extraction × 5 splits。
報告：`eval/results/openclaw_notes/`、`eval/results/openclaw_atant/`。

**openclaw 主數字（MRR）**：

| Dataset | native | notes gpt-oss | notes qwen3 | notes gemma |
|---|---|---|---|---|
| LongMemEval-S | **0.880**（r@5 93.6） | 0.820 | 0.881 | —（缺完整 gemma notes） |
| LongMemEval oracle | 0.990 | 0.998 | — | — |
| ATANT core | 0.705 | 0.764 | 0.776 | 0.771 |
| ATANT stress R2–R5 平均 | 0.847 | 0.90± | 0.91± | 0.89± |

ATANT notes 0.76–0.92，**恆高於 native 與 TagGraph**。
完整網格：`eval/results/summary_comparison_table.md`。

### 2026-07-02 — 顯著性檢定（`references/evaluations/significance_report.py`）
- **5W notes 提升 openclaw**：ATANT 三 extraction 全部 p=0.0001（+0.059~0.070）。
- **LongMemEval 反向**：gpt-oss notes 顯著差於 native（−0.060, p=0.0001）；
  qwen3 統計平手（p=0.91）。
- TagGraph-stopwords vs openclaw-native（ATANT core）不顯著（p=0.30）——
  論文 5.1 的「match or exceed」應寫 match。
- 隊友數字無 per-instance，無法檢定（待索取）。

### 2026-07-02 — nomic task prefix：負結果
dense+prefix r@5 79.0/84.1 vs 無 prefix 79.7/84.6（gpt-oss/qwen3），兩者皆略降。
此路關閉。CSV：`src/evaluations/results/offline_eval_dense_pfx_*.csv`。

### 2026-07-02 — BM25 over notes（lexical floor 炸彈）
LongMemEval-S MRR **0.759 / 0.804 / 0.739**（gpt-oss/qwen3/gemma-39），
≈ AdaptiveGraph（0.768/0.817）、輾壓 TagGraph-TFIDF（0.428/0.435）；
ATANT core 0.606。**User 決定：BM25 不進論文**，僅留 repo 備查
（`eval/results/paper_lexical/bm25_*.csv`）。風險自知：reviewer 自跑會發現 ≈ AdaptiveGraph。

## 3. 現成可引用的 per-type 亮點（gpt-oss，dense vs openclaw-notes）

- `knowledge-update` 三指標全勝：r@1 46.8/46.2、r@5 90.4/89.7、MRR 0.949/0.940。
- `single-session-preference`：r@1 76.7/73.3、MRR 0.829/0.804。
- 但 bootstrap 顯示以上邊際（1–2 案）**皆不顯著**——只能寫統計打平。
- 可寫的故事：dense 免工程在 4/6 題型與 openclaw 統計打平 + 效率軸
  （lexical ingest 成本 0 vs openclaw 16s/案）。

## 4. 機制診斷（2026-07-06 分析）

- **retrieval 端沒有 prompt 可改**：TagGraph `retrieve()` 是純 lexical pipeline，
  無 LLM 參與。瓶頸鏈：oracle MRR 1.000（詞彙對齊時完美）→ 真實 query 0.43
  （paraphrase 崩潰）→ BM25 同 notes 0.76+（無圖的 lexical 都贏 → tag/graph
  scoring 是淨負）→ dense 0.82+。**是 methodology 問題**。
- **ss-assistant 是 extraction prompt 問題**：`prompts.py` Extraction Principle 7
  明文禁止 assistant-only facts，且 note body 只存 `prompt + summary（≤30字）`
  （`graph.py` remember()）——assistant 回答全文從未進 note。這是 per-question
  diff 全 0（表徵天花板）的直接機制。qwen3 98.2 vs gpt-oss 67.9 疑似
  qwen3 沒守 rule 7（待實驗 #5 驗證）。
- **修 rule 7 = 介入實驗**：改 prompt 重抽 → 若 ss-assistant 67.9→~98，
  核心 claim 從相關性觀察升級為因果證據（AAAI 級）。

## 5. 未完成 / 待跑

| 項目 | 說明 | 狀態 |
|---|---|---|
| openclaw-ts on qwen3-small notes（~2.2h） | 驗證 84.6 vs 82.5、受控化 assistant-extraction claim | 待跑（本週 #1） |
| cross-encoder reranker §7c + depth sweep 20/50/100 | overall 贏過 82.5 的主槓桿 | design approved，未實作 |
| gemma-s_cleaned 的 openclaw | 需要隊友完整 gemma notes（本地僅 39 案） | 待隊友 |
| gpt-oss 18 個 ss-assistant miss 案內容檢查 | assistant-extraction claim 機制證據 | 待做（本週 #5） |
| 隊友 LongMemEval 計分協定確認 | 他的 lexical 數字與我們接近但不同（tfidf 0.428 vs 0.462） | 待確認 |

## 6. 關鍵路徑

- 我方 eval：`references/evaluations/offline_eval.py`（`--retrieval {lexical,dense}`）
- dense scorer：`src/methods/tag_graph/dense.py`
- openclaw bench：`~/openclaw-memory-bench/openclaw-src/bench/longmemeval-notes.ts`、`bench/atant.ts`
- openclaw 報告：`eval/results/openclaw_notes/report_s_cleaned_gpt-oss_n500.json` 等
- ATANT eval：`references/evaluations/atant_offline_eval.py`
- 顯著性：`references/evaluations/paired_bootstrap.py`、`significance_report.py`
  （輸出 `eval/results/significance_report.txt`）
- 彙整表：`eval/results/summary_comparison_table.md`、`summary_comparison_by_type.csv`（隊友網格）
