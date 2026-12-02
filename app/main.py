"""FastAPI 外壳：把图包成一个 HTTP 接口，带会话记忆。

启动（在 项目/ 目录下）：
    python -m uvicorn app.main:app --port 8011
然后打开 http://127.0.0.1:8011
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from fastapi import FastAPI
from fastapi.responses import FileResponse
from langgraph.checkpoint.memory import MemorySaver
from pydantic import BaseModel

from agent.graph import build

app = FastAPI(title="知识库 Agent")
GRAPH = build(MemorySaver())     # 进程启动时编译一次，模型也只加载一次

STATIC = Path(__file__).parent / "static"


class Ask(BaseModel):
    question: str
    session_id: str = "default"   # 同一个 id = 同一段对话


@app.get("/")
def index():
    return FileResponse(STATIC / "index.html")


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/chat")
def chat(req: Ask):
    t0 = time.perf_counter()
    cfg = {"configurable": {"thread_id": req.session_id}}
    st = GRAPH.invoke({
        "question": req.question,
        "retrieve_tries": 0,
        "answer_tries": 0,
        "hits": [],               # 每轮重置，避免上一轮的引用串到这一轮
        "needs_human": False,
        "critique": "",
    }, cfg)
    hits = st.get("hits", [])
    return {
        "answer": st.get("answer", ""),
        "intent": st.get("intent"),
        "needs_human": bool(st.get("needs_human", False)),
        "sources": sorted({f"{m.get('file')} · {m.get('section')}" for _, m in hits}),
        "seconds": round(time.perf_counter() - t0, 2),
        "turns": len(st.get("history") or []),
    }
