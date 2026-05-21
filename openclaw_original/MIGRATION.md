# MIGRATION：把 openclaw 原版接進 `mem_retrieval` 做跨語言 benchmark

把 openclaw 原版（TS）的 long-term memory 與你 Python 改寫的 `tag_graph` 放在同一個 `Base` interface 下，跑相同 corpus / queries 做比較。

## TL;DR

- 原版 TS 不搬、不重寫。Python 側寫 `OriginalTagGraph(Base)` adapter，用 subprocess 呼叫一支新的 TS 單 query CLI。
- 兩邊共用 `bench/corpus.ts` 產生的 synthetic corpus（dump 成 JSON 給 Python 讀）。
- 一支 `src/benchmark.py` 跑兩邊，輸出 recall@1 / recall@k / MRR / p50 latency 對照表。

---

## 0. 現況盤點

| 項目 | 原版 (openclaw) | 修改版 (mem_retrieval) |
|---|---|---|
| 語言 | TypeScript / Node | Python |
| 位置 | `~/openclaw-memory-bench/openclaw-src/` | `src/methods/tag_graph/` |
| 檢索方式 | embedding (LM Studio nomic-embed) | tag-graph + ontology |
| 入口 | `getMemorySearchManager()` → `MemoryIndexManager.{sync, search}` | `TagGraph(Base)` → `.remember()` / `.query()` |
| Storage | `~/openclaw-memory-bench/fakehome/.openclaw/workspace/memory/*.md` | `Base.storage_dir` 指定的目錄 |
| 已有 bench | `bench/run.ts`（synthetic corpus + recall/MRR/latency） | 還沒 |

**前置：**
- LM Studio 跑在 `http://localhost:1234`，model `text-embedding-nomic-embed-text-v1.5`
- `pnpm` 已安裝；`pnpm exec tsx bench/run.ts` 可以從 `openclaw-src/` 跑起來
- Python 環境裝好 `src/requirements.txt`

---

## 1. 目標檔案結構

```
mem_retrieval/
├── src/
│   ├── benchmark.py                       # NEW — 跨語言 benchmark harness
│   ├── methods/
│   │   ├── base.py                        # 已存在，不動
│   │   ├── models.py                      # 已存在，RetrievalHit
│   │   └── tag_graph/
│   │       ├── graph.py                   # 你的修改版（已 connect Base）
│   │       ├── retrieval.py / ...
│   │       └── original/                  # NEW
│   │           ├── __init__.py
│   │           ├── README.md              # 指向 openclaw-src，記怎麼跑
│   │           └── adapter.py             # OriginalTagGraph(Base)
│   └── ...
└── bench_data/                            # NEW — corpus dump (gitignore)
    ├── corpus.json
    └── queries.json
```

TS 側只新增一支：

```
~/openclaw-memory-bench/openclaw-src/bench/
├── run.ts                                 # 已存在
├── corpus.ts                              # 已存在
├── longmemeval.ts                         # 已存在
├── dump-corpus.ts                         # NEW — 把 corpus + queries 寫成 JSON
└── query-one.ts                           # NEW — 接 Python adapter 的單 query CLI
```

---

## 2. Step-by-step

### Step 1 — Python 側骨架

建立空目錄與檔案：

```bash
mkdir -p src/methods/tag_graph/original
touch src/methods/tag_graph/original/__init__.py
```

### Step 2 — `original/adapter.py`：原版 adapter

`OriginalTagGraph(Base)`：
- `__init__(storage_dir, llm=None)` — `storage_dir` 對應 openclaw 的 `memory/` 路徑。`llm` 不使用（保留原狀，不動 TS 的 embedding 路徑）。
- `remember(raw_text, metadata=None)` — 直接寫 `<uuid>.md` 到 `self.storage_dir`，**不呼叫 TS**。下一次 `query()` 之前 manager 會 `sync()` 把新檔吃進去（或在 adapter 裡記 dirty flag，第一次 query 前先呼叫一支 `sync-cli.ts`）。
- `query(question, k=5) -> List[RetrievalHit]` — `subprocess.run(["pnpm", "exec", "tsx", "bench/query-one.ts", question, str(k)], cwd=OPENCLAW_SRC, ...)`，parse stdout JSON `[{path, score}, ...]` 回 `RetrievalHit`。

關鍵實作細節：
- `cwd` 一定要設成 `~/openclaw-memory-bench/openclaw-src`（因為 `tsx` 解析 tsconfig path alias 時要從那邊起算）。
- `env` 要傳 `HOME=~/openclaw-memory-bench/fakehome`（看 `bench/run.ts` 41–73 行），不然 `loadConfig()` 找不到 `openclaw.json`。
- subprocess 要 buffer，**不要** `text=True` + 大 corpus 同時開太多 worker（embedding provider 有 `nonBatchConcurrency: 4`）。
- 第一次 `query` 之前 lazy 跑一次 `manager.sync({force: true})` —— 簡單做法：在 adapter `__init__` 直接 spawn 一次 `bench/sync-cli.ts`，或讓 `query-one.ts` 自己處理。

骨架（**未測試**，需要你補完）：

```python
# src/methods/tag_graph/original/adapter.py
import json
import os
import subprocess
import uuid
from pathlib import Path
from typing import List, Optional

from src.llm.base import LLMClient
from src.methods.base import Base
from src.methods.models import RetrievalHit

OPENCLAW_SRC = Path.home() / "openclaw-memory-bench" / "openclaw-src"
FAKE_HOME = Path.home() / "openclaw-memory-bench" / "fakehome"


class OriginalTagGraph(Base):
    def __init__(self, storage_dir: Path, llm: Optional[LLMClient] = None):
        super().__init__(storage_dir, llm)
        self._dirty = True

    def _env(self) -> dict:
        env = os.environ.copy()
        env["HOME"] = str(FAKE_HOME)
        env.pop("XDG_CONFIG_HOME", None)
        env.pop("XDG_DATA_HOME", None)
        env.pop("XDG_STATE_HOME", None)
        return env

    def _sync_if_needed(self):
        if not self._dirty:
            return
        subprocess.run(
            ["pnpm", "exec", "tsx", "bench/sync-cli.ts"],
            cwd=OPENCLAW_SRC, env=self._env(), check=True,
        )
        self._dirty = False

    def remember(self, raw_text: str, metadata: dict = None):
        doc_id = (metadata or {}).get("id") or uuid.uuid4().hex[:12]
        (self.storage_dir / f"{doc_id}.md").write_text(raw_text, encoding="utf-8")
        self._dirty = True

    def query(self, question: str, k: int = 5) -> List[RetrievalHit]:
        self._sync_if_needed()
        proc = subprocess.run(
            ["pnpm", "exec", "tsx", "bench/query-one.ts", question, str(k)],
            cwd=OPENCLAW_SRC, env=self._env(),
            capture_output=True, text=True, check=True,
        )
        hits = json.loads(proc.stdout)
        return [RetrievalHit(path=h["path"], score=h["score"], content=h.get("content", ""))
                for h in hits]
```

### Step 3 — TS 側兩支 CLI

兩支都直接 copy 自 `bench/run.ts` 的 boot 段（lines 38–88，從 `process.env.HOME = ...` 到 `const manager = result.manager`）。差別只在最後做什麼。

**`bench/sync-cli.ts`**：boot 後跑 `await manager.sync({reason: "adapter-sync", force: true});` 然後 exit。

**`bench/query-one.ts`**：boot 後讀 `process.argv[2]` (question) 與 `process.argv[3]` (k)，跑 `manager.search(q, {maxResults: k, sessionKey: "adapter"})`，把 `[{path, score}]` 印到 stdout（**注意：不要 console.log 任何別的東西**，否則 Python 那邊 `json.loads` 會炸；boot 過程的 log 走 `console.error`）。

> ⚠️ 把 `bench/run.ts` 的 boot 段抽成 shared module `bench/boot.ts` 比較乾淨，但會碰到 `process.env.HOME` 必須在 dynamic import 之前設好的時序限制（看 `run.ts:67–73` 的註解）。先 copy-paste 兩份，跑通再 refactor。

### Step 4 — corpus dump（兩邊共用 input）

**`bench/dump-corpus.ts`**（10 行內）：

```ts
import * as fs from "node:fs";
import { buildCorpus } from "./corpus.ts";

const n = Number(process.env.BENCH_NUM_DOCS ?? 50);
const { docs, queries } = buildCorpus(n);
fs.mkdirSync("bench_data", { recursive: true });
fs.writeFileSync("bench_data/corpus.json", JSON.stringify(docs, null, 2));
fs.writeFileSync("bench_data/queries.json", JSON.stringify(queries, null, 2));
console.log(`dumped ${docs.length} docs / ${queries.length} queries`);
```

Python `benchmark.py` 讀同一份 JSON，餵兩個 method 一樣的 input。

### Step 5 — `src/benchmark.py`

職責：
1. 讀 `bench_data/corpus.json` + `bench_data/queries.json`
2. 為 `TagGraph` 與 `OriginalTagGraph` 各自準備乾淨 storage（前者：tmpdir；後者：`~/openclaw-memory-bench/fakehome/.openclaw/workspace/memory/`，先 rm -rf 再建）
3. 各自 `remember()` 每個 doc，然後 `query()` 每個 question
4. 對齊「ground truth」：原版 `query.targetDocId` 在 hits 裡的 rank（用 `Path(hit.path).stem` 比對 doc id）
5. 算 metrics：recall@1, recall@k, MRR, p50 latency
6. 印 markdown 表

骨架：

```python
# src/benchmark.py
import json, time, statistics, shutil
from pathlib import Path
from src.methods.tag_graph.graph import TagGraph
from src.methods.tag_graph.original.adapter import OriginalTagGraph, FAKE_HOME
from src.llm.dummy import DummyLLM  # 或你實際在用的

K = 10
CORPUS = json.loads(Path("bench_data/corpus.json").read_text())
QUERIES = json.loads(Path("bench_data/queries.json").read_text())

def run_one(method, name):
    for d in CORPUS:
        method.remember(d["text"], metadata={"id": d["id"]})
    latencies, ranks = [], []
    for q in QUERIES:
        t = time.perf_counter()
        hits = method.query(q["text"], k=K)
        latencies.append((time.perf_counter() - t) * 1000)
        rank = next((i+1 for i, h in enumerate(hits)
                     if Path(h.path).stem == q["targetDocId"]), None)
        ranks.append(rank)
    return {
        "name": name,
        "recall@1": sum(1 for r in ranks if r == 1) / len(ranks),
        f"recall@{K}": sum(1 for r in ranks if r and r <= K) / len(ranks),
        "MRR": sum(1/r for r in ranks if r) / len(ranks),
        "p50_ms": statistics.median(latencies),
    }

# tag_graph
tg_dir = Path("/tmp/bench_tag_graph"); shutil.rmtree(tg_dir, ignore_errors=True)
tg = TagGraph(tg_dir, llm=DummyLLM())
# original
og_dir = FAKE_HOME / ".openclaw" / "workspace" / "memory"
shutil.rmtree(og_dir, ignore_errors=True); og_dir.mkdir(parents=True)
og = OriginalTagGraph(og_dir)

for r in [run_one(tg, "tag_graph (Python)"), run_one(og, "original (TS)")]:
    print(r)
```

---

## 3. 跑通驗證順序

照這順序跑，每一步壞掉先停下來修：

1. **原版 bench 還活著嗎** — `cd ~/openclaw-memory-bench/openclaw-src && pnpm exec tsx bench/run.ts`
   應該看到 ingest + recall/MRR 報告，沒看到就先解這個（LM Studio 沒開、`openclaw.json` 沒生成、pnpm 沒裝…）。
2. **dump corpus** — `BENCH_NUM_DOCS=20 pnpm exec tsx bench/dump-corpus.ts`
   檢查 `bench_data/corpus.json` 和 `queries.json` 是否合理。
3. **TS sync + query CLI 個別跑** — 手動 `pnpm exec tsx bench/sync-cli.ts`、`pnpm exec tsx bench/query-one.ts "some query" 5`，stdout 是不是純 JSON。
4. **Python adapter 接得到 TS** — 寫個 5 行 `__main__` 測 `OriginalTagGraph(...).query("...", k=3)`。
5. **完整 benchmark** — `python -m src.benchmark`，對著兩邊比較表 sanity check。

---

## 4. 已知的雷

| 雷 | 怎麼處理 |
|---|---|
| `tag_graph` 走 LLM-based 5W 抽取，原版走 embedding。**input 同一份 raw text，但 `tag_graph.remember()` 會呼叫 `self.llm.generate_json(...)`** | benchmark 要設定一個能用的 LLM（不是 DummyLLM 就要錢/要 LM Studio chat endpoint）。先用 LM Studio 跑 chat model 或直接用 `gemini`/`openai` client。 |
| `tag_graph._refresh_engine()` 每次 `remember()` 都重建整張 graph — N 個 doc 是 O(N²) ingest | benchmark 50 doc 還好；要跑 LongMemEval 級別要先改成 batch ingest。 |
| `tag_graph` 預期 storage 裡有 `ontology.md`，沒有會丟 `FileNotFoundError`（看 `graph.py:43`） | benchmark 起頭先寫一個空 `ontology.md` 進 `tg_dir`。 |
| `references/memory_orchestrator.py` 的 import 是壞的（`from models import ...` 缺 prefix） | 跟這次 migration 無關，但你之後要用 `main.py` 起 FastAPI 會炸。順手 fix 或 archive。 |
| openclaw `MemoryIndexManager` 有 sqlite cache 在 `~/openclaw-memory-bench/fakehome/.openclaw/memory/` | 每次 benchmark 開頭 rm 一次保證冷啟動；不然會吃到上一輪 cache。 |
| Python 改版的 retrieval 跟原版的 ground truth 對齊 — 原版 corpus 的 `targetDocId` 是針對 embedding similarity 設計的，tag_graph 可能 recall 很低，**這不是 bug，是 method 差異** | benchmark 報告要把這點寫清楚。要更公平的話換成 LongMemEval (`bench/longmemeval.ts`)。 |

---

## 5. 後續可選

- 把 `bench/longmemeval.ts` 也接上 — 比 synthetic corpus 公平很多
- TS 兩支 CLI 抽成 `bench/boot.ts` shared module（注意 HOME 時序）
- benchmark 加 `--method tag_graph,original` 篩選與 `--num-docs` 參數
- JSON 輸出 + matplotlib 畫 recall@k 曲線

---

## 6. Files Checklist

新增：
- [ ] `src/methods/tag_graph/original/__init__.py`
- [ ] `src/methods/tag_graph/original/README.md`
- [ ] `src/methods/tag_graph/original/adapter.py`
- [ ] `src/benchmark.py`
- [ ] `~/openclaw-memory-bench/openclaw-src/bench/dump-corpus.ts`
- [ ] `~/openclaw-memory-bench/openclaw-src/bench/sync-cli.ts`
- [ ] `~/openclaw-memory-bench/openclaw-src/bench/query-one.ts`
- [ ] `.gitignore` 加 `bench_data/`

不動：
- `src/methods/base.py`
- `src/methods/tag_graph/*.py`（你的修改版）
- openclaw-src 任何現有檔（只新增 bench/ 內 3 支）
