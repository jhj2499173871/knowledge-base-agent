"""跑五句话，看它们各自走了哪条路径。

用法：python scripts/run_agent.py
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from agent.graph import build

QUESTIONS = [
    "你好呀",
    "发票怎么开？",
    "单个文件最大多少 MB？",
    "上传一直报 4003 怎么办？",
    "你们支持私有化部署吗？",
]

if __name__ == "__main__":
    app = build()
    for q in QUESTIONS:
        print("\n" + "=" * 70)
        print("问：", q)
        t0 = time.perf_counter()
        st = app.invoke({"question": q, "retrieve_tries": 0, "answer_tries": 0})
        print("-" * 70)
        print("答：", (st.get("answer") or "").strip()[:300])
        print(f"意图={st.get('intent')} 转人工={st.get('needs_human')} "
              f"检索次数={st.get('retrieve_tries')} 重答次数={st.get('answer_tries', 0)} "
              f"耗时={time.perf_counter() - t0:.1f}s")
