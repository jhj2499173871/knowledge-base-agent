"""命令行问答：python scripts/ask.py "单个文件最大多少 MB？"

这一版只有「检索 → 生成」，没有路由、没有自检。
图（LangGraph）会在阶段 2 把这两个函数接起来。
"""
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

if hasattr(sys.stdout, "reconfigure"):        # Windows 控制台默认 GBK，¥ 会报错
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from dotenv import load_dotenv
from openai import OpenAI

import config
from rag.retrieve import search

load_dotenv(config.ROOT / ".env")

PROMPT = """严格依据下面的资料回答问题。规则：
1. 每个结论后标注来源，格式 [文件名 · 章节]
2. 资料中没有依据时，只回答「资料中未提及」，禁止推测
3. 不要使用资料以外的知识

资料：
{context}"""


def ask(question: str):
    t0 = time.perf_counter()
    hits = search(question)

    context = "\n\n".join(
        f"[{m.get('file')} · {m.get('section')}]\n{text}" for text, m in hits)

    client = OpenAI(api_key=os.getenv("DEEPSEEK_API_KEY"), base_url=config.BASE_URL)
    r = client.chat.completions.create(
        model=config.CHAT_MODEL,
        messages=[{"role": "system", "content": PROMPT.format(context=context)},
                  {"role": "user", "content": question}],
        temperature=0.3, max_tokens=800)

    return {
        "answer": r.choices[0].message.content,
        "sources": [f"{m.get('file')} · {m.get('section')}" for _, m in hits],
        "tokens": f"{r.usage.prompt_tokens} in / {r.usage.completion_tokens} out",
        "cost": (r.usage.prompt_tokens * 2 + r.usage.completion_tokens * 8) / 1_000_000,
        "seconds": time.perf_counter() - t0,
        "finish": r.choices[0].finish_reason,
    }


if __name__ == "__main__":
    q = sys.argv[1] if len(sys.argv) > 1 else "单个文件最大多少 MB？"
    out = ask(q)
    print(f"\n问：{q}\n")
    print(out["answer"])
    print(f"\n引用：{out['sources']}")
    print(f"用量：{out['tokens']}　成本：¥{out['cost']:.5f}　"
          f"耗时：{out['seconds']:.2f}s　finish={out['finish']}")
