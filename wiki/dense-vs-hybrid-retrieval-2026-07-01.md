# Dense vs Dense+Lexical (hybrid RRF) — retrieval comparison (2026-07-01)

**Dataset:** `longmemeval_s_cleaned`（oracle 為 `longmemeval_oracle`）· 同一批 5W notes、depth=40 → session de-dup
**dense:** 1 note = 1 vector，`nomic-embed-text-v1.5`（LM Studio），cosine top-k（`src/methods/tag_graph/dense.py`）
**hybrid:** RRF(K=60) 融合 TagGraph lexical 排名 + dense 排名（§6 時的實作；已於 §7b 移除程式碼，數字保留為紀錄）
**來源 CSV:** `references/evaluations/results/offline_eval_{dense,hybrid}_<extraction>.csv`
**指標:** session-level recall@1/3/5、MRR（與 openclaw 比較採同一定義）

**一句話結論：hybrid（dense+lexical RRF）在所有大 N 資料集、所有題型、所有指標上都輸給純 dense。**
唯一例外是 gemma（N=39，最弱的 extraction），lexical 訊號才有加分。詳細診斷見
`wiki/longmemeval-openclaw-vs-taggraph-same-notes.md` §6–7。

---

## 1. Overall（各 extraction）

| extraction | N | 指標 | dense | hybrid | Δ (hybrid−dense) |
|---|---|---|---|---|---|
| gpt-oss | 500 | recall@1 | **47.8** | 40.6 | −7.2 |
| gpt-oss | 500 | recall@3 | **74.0** | 67.6 | −6.4 |
| gpt-oss | 500 | recall@5 | **79.7** | 74.4 | −5.3 |
| gpt-oss | 500 | MRR | **0.797** | 0.733 | −0.064 |
| qwen3-small | 500 | recall@1 | **51.8** | 40.2 | −11.6 |
| qwen3-small | 500 | recall@3 | **78.7** | 70.4 | −8.3 |
| qwen3-small | 500 | recall@5 | **84.6** | 78.7 | −5.9 |
| qwen3-small | 500 | MRR | **0.850** | 0.745 | −0.105 |
| gemma | 39 | recall@1 | 64.1 | **69.2** | +5.1 |
| gemma | 39 | recall@5 | 71.8 | **74.4** | +2.6 |
| gemma | 39 | MRR | 0.679 | **0.712** | +0.033 |
| oracle·gpt-oss | 500 | recall@5 | 99.9 | 99.9 | 0（全指標同分） |

---

## 2. gpt-oss（N=500）per question_type

| question_type | n | r@1 dense | r@1 hyb | r@3 dense | r@3 hyb | r@5 dense | r@5 hyb | MRR dense | MRR hyb |
|---|---|---|---|---|---|---|---|---|---|
| overall | 500 | **47.8** | 40.6 | **74.0** | 67.6 | **79.7** | 74.4 | **0.797** | 0.733 |
| single-session-user | 70 | **80.0** | 67.1 | **94.3** | 90.0 | **95.7** | 94.3 | **0.868** | 0.793 |
| single-session-preference | 30 | **76.7** | 53.3 | **86.7** | 70.0 | **90.0** | 70.0 | **0.829** | 0.645 |
| multi-session | 133 | **35.1** | 33.4 | **76.7** | 70.0 | **88.9** | 81.9 | **0.892** | 0.872 |
| knowledge-update | 78 | **46.8** | 40.4 | **88.5** | 81.4 | **90.4** | 85.9 | **0.949** | 0.872 |
| temporal-reasoning | 133 | **29.3** | 27.0 | **51.9** | 49.1 | **58.6** | 56.4 | **0.620** | 0.577 |
| single-session-assistant | 56 | **67.9** | 50.0 | **67.9** | 57.1 | **67.9** | 60.7 | **0.679** | 0.550 |

dense 在 6/6 題型 × 4/4 指標全勝。hybrid 傷最重的是 single-session-preference（r@5 −20.0）
與 single-session-assistant（r@1 −17.9）。

---

## 3. qwen3-small（N=500）per question_type

| question_type | n | r@1 dense | r@1 hyb | r@3 dense | r@3 hyb | r@5 dense | r@5 hyb | MRR dense | MRR hyb |
|---|---|---|---|---|---|---|---|---|---|
| overall | 500 | **51.8** | 40.2 | **78.7** | 70.4 | **84.6** | 78.7 | **0.850** | 0.745 |
| single-session-user | 70 | **78.6** | 62.9 | **91.4** | 87.1 | **94.3** | 91.4 | **0.853** | 0.761 |
| single-session-preference | 30 | **76.7** | 50.0 | **86.7** | 73.3 | **86.7** | 83.3 | **0.815** | 0.640 |
| multi-session | 133 | **34.2** | 30.6 | **76.6** | 66.9 | **87.7** | 77.5 | **0.886** | 0.820 |
| knowledge-update | 78 | **34.6** | 32.7 | **62.2** | 59.6 | 63.5 | 63.5 | **0.705** | 0.671 |
| temporal-reasoning | 133 | **40.0** | 32.0 | **73.8** | 63.5 | **82.8** | 76.0 | **0.850** | 0.731 |
| single-session-assistant | 56 | **98.2** | 58.9 | **98.2** | 87.5 | **98.2** | 91.1 | **0.982** | 0.739 |

注意 qwen3-small notes 上 dense 的 `single-session-assistant` 高達 **98.2**（gpt-oss notes 只有
67.9）——qwen3-small 的抽取顯然更完整地保留了 assistant 側內容；這也是 qwen3-small overall
（84.6）超過 openclaw-on-gpt-oss（82.5）的主要來源之一。反之其 `knowledge-update` 只有 63.5
（gpt-oss 90.4），兩種 extraction 各有盲區。

---

## 4. 解讀

1. **等權 RRF 是單向拖累**：lexical（r@5 41.8）遠弱於 dense（79.7），融合時 lexical 喜歡的錯誤
   note 反而把 dense 的正確命中擠出前 5。complementarity 分析（wiki §7b）：lexical 只能救回
   dense 漏掉的 ~5 案，dense 救 lexical ~84 案 — 融合天花板 ≈ dense + 1 pt。
2. **例外只在弱 extraction（gemma）**：dense 本身訊號弱時 lexical 才有加分（+2.6 r@5），但 N=39
   不具統計力。
3. **行動結論**（已執行）：放棄對稱融合（§7b 已移除 `hybrid.py`），改走 dense top-N +
   cross-encoder reranker（§7c）。
