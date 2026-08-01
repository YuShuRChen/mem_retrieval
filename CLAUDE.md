# mem_retrieval — project notes for Claude Code

長期記憶檢索研究：TagGraph（5W notes + tag/graph walk）vs openclaw（dense chunk retrieval）
on LongMemEval。目標 COLM 2026 workshop（截止：2026-07 第一週）。

## 目前狀態（2026-07-01）

- **H2 confirmed**：同一批 5W notes 上，dense 檢索全面勝過 lexical TagGraph
  （openclaw r@5 82.5 vs TagGraph 41.8）。主結果與公平性驗證：
  `wiki/longmemeval-openclaw-vs-taggraph-same-notes.md`。
- **dense vs dense+lexical（hybrid RRF）**：hybrid 在大 N 上全面輸給純 dense
  （gpt-oss overall r@5 74.4 vs 79.7；qwen3-small 78.7 vs 84.6），所有題型所有指標皆負；
  已移除 RRF 程式碼。完整比較表：`wiki/dense-vs-hybrid-retrieval-2026-07-01.md`。
- **現成贏過 openclaw 的數字**（gpt-oss，dense）：`knowledge-update` 三指標全勝
  （r@1 46.8/46.2、r@5 90.4/89.7、MRR 0.949/0.940）；`single-session-preference`
  r@1 76.7/73.3、MRR 0.829/0.804。邊際僅 1–2 案，論文需配 paired bootstrap。
- **論文核心 claim（每個實驗都要追蹤）**：`single-session-assistant` 的瓶頸在 extraction
  而非檢索 — dense 在 qwen3-small notes 上 r@5 98.2 vs gpt-oss notes 67.9（flat across k
  = 硬表徵缺失）。反向盲區：qwen3-small 的 knowledge-update 僅 63.5 vs gpt-oss 90.4。
  **所有後續實驗報告必須單獨列 per-type 數字（尤其 ss-assistant 與 knowledge-update），
  不能只報 overall。**
- **檢索基底決策（2026-07-01 定案）**：用**純 dense**，不做對稱融合。等權 RRF hybrid
  在大 N 上全面輸 dense（fusion 天花板 ≈ dense+1pt < openclaw 82.5）；要加東西加在
  dense 下游（rerank），不是旁邊（fuse）。gemma 例外（弱 extraction 時 lexical 才加分）。

## 本週實驗計畫（COLM 截止，2026-07-01 排定）

依賴：#1、#2 共用 LM Studio，先發 #1；#3 疊在 #2 結果上；#4、#5 CPU 隨時可做。

| # | 實驗 | 目的 | 狀態 |
|---|---|---|---|
| 1 | openclaw-ts on qwen3-small notes（~2.2h） | 把 assistant-extraction claim 變受控比較；驗證 84.6 vs 82.5 | 待跑 |
| 2 | dense.py 加 nomic task prefix + N=500 重跑（gpt-oss、qwen3-small） | 唯一免費的 overall 贏面槓桿（差距僅 2.8pt；兩引擎都沒用 prefix，公平） | 待跑 |
| 3 | §7c cross-encoder reranker（`rerank.py`）+ depth sweep 20/50/100 | overall 贏過 82.5 的主槓桿，疊在 #2 上 | design approved，未實作 |
| 4 | paired bootstrap 顯著性檢定（`references/evaluations/paired_bootstrap.py`） | knowledge-update/preference 贏面僅 1–2 案，必須有檢定 | ✅ 完成 2026-07-01 |
| 5 | gpt-oss 18 個 ss-assistant miss 案 notes 內容檢查 + 兩 extraction 的 assistant 側內容量化比較 | assistant-extraction claim 的機制性證據 | 待做 |
| 6 | BM25 baseline（U4，lexical floor） | 光譜完整性；時間不夠可砍 | 待做 |

**本週明確放棄**：LLM-judge QA（U8，聲明 retrieval-only scope）、Neo4j GraphRAG（U6）、
LoCoMo、BGE-M3 robustness、temporal-reasoning 40 案診斷。

## ATANT / oracle 排程（2026-07-01 深夜排定）

- **ATANT 現況**：gpt-oss 抽取**早已完成**（5 splits × 50 stories，
  `data/atant/<split>/tag_graph/openai/gpt-oss/`）。沒有 gold session 標籤 →
  計分用 content-match MRR（strict=全部 expected 字串 / any=任一），
  新 eval：`references/evaluations/atant_offline_eval.py`。
- **oracle × tag_graph 已完成**（basic/stopwords/tfidf MRR 1.000、dense r@5 99.9）
  ——不用重跑。
- **過夜佇列已完成（2026-07-02 01:06，22/22 成功，零失敗）**。openclaw 欄已填進
  論文 Table 1（native：s_cleaned 0.880 / oracle 0.990 / ATANT core 0.705 /
  stress 平均 0.847）；notes 受控數字在 `summary_comparison_table.md`
  （ATANT notes 0.76–0.92，恆高於 native 與 TagGraph）。原始佇列說明：
  ①openclaw-notes × oracle gpt-oss；②openclaw native × oracle；
  ③ATANT native × 5 splits；④ATANT notes × 3 extraction × 5 splits。
  新 bench：`openclaw-src/bench/atant.ts`（BENCH_MODE=native|notes，content-match
  strict/any 計分，協定同 atant_offline_eval.py）。報告 →
  `eval/results/openclaw_atant/` 與 `openclaw_notes/`。
- **openclaw 欄現成數字**：LongMemEval-S native MRR 0.880（r@5 93.6，
  `fakehome/longmemeval-report.json`）；notes 模式 gpt-oss 0.820 / qwen3 0.881。
  **缺口：gemma-s_cleaned 的 openclaw 需要隊友的完整 gemma notes**（本地只有 39 案）。
- **BM25 炸彈（2026-07-02）**：BM25 over notes 在 LongMemEval-S MRR **0.759/0.804/0.739**
  （gpt-oss/qwen3/gemma-39），≈ AdaptiveGraph（0.768/0.817）、輾壓 TagGraph-TFIDF
  （0.428/0.435）；ATANT core 0.606（介於 Adaptive 0.544 與 TagGraph 0.68 之間）。
  **User 決定（2026-07-02）：BM25 不進論文**，結果僅留 repo 備查
  （`eval/results/paper_lexical/bm25_*.csv`，我們的協定，與隊友網格有小差）。
  風險自知：reviewer 若自己跑 BM25 會發現 ≈ AdaptiveGraph。
- **顯著性（2026-07-02，`references/evaluations/significance_report.py`）**：
  5W-notes 提升 openclaw 在 ATANT 三 extraction 全部 p=0.0001（+0.059~0.070）；
  LongMemEval gpt-oss 顯著變差（−0.060, p=0.0001）、qwen3 統計平手（p=0.91）；
  TagGraph-stopwords vs openclaw-native（ATANT core）不顯著（p=0.30）——
  5.1「match or exceed」該寫 match。隊友數字無 per-instance，無法檢定，已列待索取。
- **引用已補**：references.bib 17 條；intro/related/method/experiment 已插 \citep；
  **ATANT 引用是 TODO 佔位（atant2026），投稿前必填真實出處**；
  experiment.tex 新增 openclaw 參照系統介紹段（原本 Table 1 有欄但正文沒介紹）。
- **nomic prefix 槓桿：負結果（2026-07-02）**——dense+prefix r@5 79.0/84.1 vs
  無 prefix 79.7/84.6，兩個 extraction 都略降，此路關閉（CSV 在
  `src/evaluations/results/offline_eval_dense_pfx_*.csv`）。剩 reranker（§7c）未試。
- 修好的 import：`atant_to_taggraph.py`/`longmemeval_to_taggraph.py`
  （src.evaluations → 同目錄 sibling import）。`--limit` 預設 1，全量要 `--limit 250`。

**Bootstrap 檢定結果（2026-07-01，dense vs openclaw，gpt-oss，10k resamples）**：
knowledge-update / preference 的「贏」**皆不顯著**（p≈0.7）——論文只能寫「統計上打平」，
不能寫「贏」。顯著的差全是 openclaw 勝：temporal（三指標 p≤0.001）、multi-session r@5、
overall r@5/MRR。**重要機制發現**：single-session-assistant 的 per-question diff 全為 0
（CI 零寬）——兩引擎在每一題上命中/失誤完全相同 → 該題型是 notes 的表徵上限，
直接支持 assistant-extraction claim。可寫的故事：dense 免工程在 4/6 題型與 openclaw
統計打平＋效率軸（lexical ingest 成本 0 vs openclaw 16s/案）；「贏」要靠 #2/#3 槓桿。

## 關鍵路徑

- 評測入口：`references/evaluations/offline_eval.py`（`--retrieval {lexical,dense}`）
- dense scorer：`src/methods/tag_graph/dense.py`（nomic via LM Studio）
- 結果 CSV：`references/evaluations/results/offline_eval_<retrieval>_<extraction>.csv`
- openclaw 對照：`eval/results/openclaw_notes/report_s_cleaned_gpt-oss_n500.json`
- openclaw bench（外部 repo）：`~/openclaw-memory-bench/openclaw-src/bench/longmemeval-notes.ts`
- 設計文件：`docs/superpowers/specs/2026-06-30-openclaw-vs-taggraph-controlled-retrieval-design.md`
- **論文（COLM 2026 LaTeX，正式版）**：`Knowledge_Graph_For_AI_Agents__Long_Term_Memory/`
  （repo 內）。**Scope 決策（2026-07-01，user 定案）**：純 graph 方法內部比較
  （TagGraph-Basic/Stopwords/TFIDF + AdaptiveGraph），**不含 dense/openclaw**；
  AdaptiveGraph（PageRank）與 ATANT 數字**由隊友提供**（repo 裡沒有實作），
  results.tex/discussion.tex 已寫好並留 `TODO(teammate)` 空位。真實數字來源：
  `eval/results/paper_lexical/<variant>_<extraction>.csv`（3 變體 × 3 extraction
  + oracle × 3 變體，variant 開關在 `retrieval.py`/`offline_eval.py --lexical-variant`）。
  **2026-07-01 深夜起，論文數字單一來源 = 隊友網格**
  `eval/results/summary_comparison_by_type.csv`（7 資料集 × 3 extraction × 4 configs
  含 adaptive_graph；gemma 已是完整 N=500）。Table 1/2、5.2/5.5、6.1/6.2/6.3/6.6
  已全面改用該來源；openclaw (orig.) 欄預留待填。彙整表：
  `eval/results/summary_comparison_table.md`。**待辦：跟隊友確認 LongMemEval
  計分協定（session-level? depth?）**——他的 lexical 數字與我們 offline_eval
  接近但不同（例 tfidf gpt-oss 0.428 vs 0.462）。我們自跑的
  `eval/results/paper_lexical/*` 保留作交叉驗證，不再進論文。
  Desktop 的 `claude code/wiki/projects/graph-memory-paper-draft.md` 是舊框架
  （EMNLP、含 dense/openclaw），已被此 LaTeX 版取代。
- **已知問題**：`tests/tag_graph` 有 5 個 pre-existing 失敗（§7a 改寫遺留，
  與 variant switch 無關），deadline 後要修。

## 評測慣例

- 指標：session-level recall@1/3/5 + MRR，depth=40 檢索 → note→session 映射
  （`map_notes_to_sessions`）→ de-dup → slice to k。兩引擎定義完全一致。
- 主資料集 `longmemeval_s_cleaned` · gpt-oss extraction（N=500）；ablation 用
  qwen3-small（N=500）、gemma（N=39）；`longmemeval_oracle` 做 ceiling。
- retrieval-only 跑法用 `--llm dummy`（不算 QA 分數）。
