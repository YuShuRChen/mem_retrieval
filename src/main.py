import os
import logging
from pathlib import Path
from typing import Optional, List
from dataclasses import asdict

from fastapi import FastAPI
from pydantic import BaseModel

from references.memory_orchestrator import MemoryOrchestrator

app = FastAPI(title="graph-memory", version="0.7.0")

# 路徑設定
PLUGIN_DATA_DIR = Path(os.path.expanduser("~/.openclaw/plugin-data/graph-memory"))
NOTES_DIR = PLUGIN_DATA_DIR / "notes"
ONTOLOGY_FILE = PLUGIN_DATA_DIR / "ontology.md"
CONTEXT_CHAR_LIMIT = 4000

# 日誌設定
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("graph-memory")

class RetrieveRequest(BaseModel):
    prompt: str
    k: int = 3

class RememberRequest(BaseModel):
    # 接收 LLM 提取後的 5W JSON 數據
    who: List[str] = ["n/a"]
    what: List[str] = ["n/a"]
    when: List[str] = ["n/a"]
    where: List[str] = ["n/a"]
    why: List[str] = ["n/a"]
    summary: str

class PromptRequest(BaseModel):
    context: str

class GlobalState:
    orchestrator: Optional[MemoryOrchestrator] = None

state = GlobalState()

def get_orchestrator() -> MemoryOrchestrator:
    """取得或初始化管理員"""
    if state.orchestrator is None:
        logger.info("Initializing MemoryOrchestrator...")
        state.orchestrator = MemoryOrchestrator(NOTES_DIR, ONTOLOGY_FILE)
    return state.orchestrator

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/get-extraction-prompt")
def get_prompt_endpoint(req: PromptRequest):
    """回傳給 TS Plugin 用於呼叫 LLM 的 Prompt"""
    orch = get_orchestrator()
    prompt = orch.get_extraction_prompt(req.context)
    return {"prompt": prompt}

@app.post("/retrieve")
def retrieve_endpoint(req: RetrieveRequest):
    """執行檢索 (Read)"""
    logger.info(f"Query: {req.prompt}")
    try:
        orch = get_orchestrator()
        # Orchestrator 內部會自動檢查 mtime 並 rebuild
        hits = orch.query(req.prompt, req.k)
        
        if not hits:
            return {"files": [], "context": "", "hits": []}
            
        context_parts = []
        files = []
        
        # 從 Orchestrator 的引擎中拿資料
        kg = orch.engine.kg
        for h in hits:
            files.append(h.path)
            if h.path in kg.nodes:
                content = kg.nodes[h.path].get("content", "")
                context_parts.append(f"### {h.path}\n{content.strip()}")

        return {
            "files": files,
            "context": "\n\n".join(context_parts),
            "hits": [asdict(h) for h in hits]
        }
    except Exception as e:
        logger.exception("Error in /retrieve")
        return {"error": str(e), "files": [], "context": ""}

@app.post("/remember")
def remember_endpoint(req: RememberRequest):
    """儲存或更新記憶 (Write/Update)"""
    logger.info(f"Remembering: {req.summary}")
    try:
        orch = get_orchestrator()
        # 直接傳入 dict 進行 5W 映射與存儲
        data = req.dict()
        orch.remember(data)
        return {"status": "success", "summary": req.summary}
    except Exception as e:
        logger.exception("Error in /remember")
        return {"status": "error", "message": str(e)}

@app.get("/debug/status")
def debug_status():
    orch = get_orchestrator()
    return {
        "notes_dir": str(NOTES_DIR),
        "notes_count": len(orch.engine.kg.nodes) if orch.engine else 0,
        "ontology_tags": orch.engine.ontology.get_all_tags() if orch.engine else []
    }
