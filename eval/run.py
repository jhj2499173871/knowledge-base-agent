"""跑评测：python eval/run.py

五个指标：
  意图准确率     —— router 判得对不对
  答案正确率     —— 关键词是否命中 / 拒答是否该拒
  转人工准确率   —— 计费类有没有真的转人工
  引用正确率     —— 引用是否精确到「文件 · 章节」且真的在检索结果里
  数字可溯源率   —— 回答里的数字能不能在资料里找到
"""
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from agent.graph import build
from agent.nodes import CITE, NUM

CASES = Path(__file__).parent / "cases.jsonl"
OUT = ROOT / "reports" / "eval.md"


def is_refusal(text: str) -> bool:
    return any(k in text for k in ("未提及", "没有相关", "没有找到", "无法回答"))


def numbers_ok(answer: str, hits) -> bool:
    corpus = "\n".join(t for t, _ in hits).replace(",", "")
    for n, unit in NUM.findall(answer):
        if n.replace(",", "") not in corpus:
            return False
    return True


def run():
    cases = [json.loads(l) for l in CASES.read_text(encoding="utf-8").splitlines() if l.strip()]
    app = build()
    rows = []

    for c in cases:
        t0 = time.perf_counter()
        st = app.invoke({"question": c["question"], "retrieve_tries": 0, "answer_tries": 0})
        cost_s = time.perf_counter() - t0

        answer = st.get("answer", "") or ""
        hits = st.get("hits", [])
        pairs = {(str(m.get("file")), str(m.get("section") or "").strip()) for _, m in hits}

        intent_ok = st.get("intent") == c["intent"]
        if c.get("refuse"):
            answer_ok = is_refusal(answer)
        elif c.get("contains"):
            answer_ok = all(k in answer for k in c["contains"])
        else:
            answer_ok = bool(answer.strip())
        handoff_ok = (st.get("needs_human") is True) if c.get("needs_human") else None
        cited = {(f.strip(), s.strip()) for f, s in CITE.findall(answer)}
        cite_ok = cited <= pairs if cited else True
        num_ok = numbers_ok(answer, hits)

        rows.append(dict(id=c["id"], q=c["question"], want=c["intent"],
                         got=st.get("intent"), intent_ok=intent_ok,
                         answer_ok=answer_ok, handoff_ok=handoff_ok,
                         cite_ok=cite_ok, num_ok=num_ok, secs=round(cost_s, 2)))

    n = len(rows)
    intent_acc = sum(r["intent_ok"] for r in rows) / n
    answer_acc = sum(r["answer_ok"] for r in rows) / n
    cite_acc = sum(r["cite_ok"] for r in rows) / n
    num_acc = sum(r["num_ok"] for r in rows) / n
    hand = [r for r in rows if r["handoff_ok"] is not None]
    hand_acc = sum(r["handoff_ok"] for r in hand) / len(hand) if hand else 1.0
    avg_s = sum(r["secs"] for r in rows) / n

    lines = [
        "# 评测报告", "",
        f"- 样本数：{n}",
        f"- 意图准确率：{intent_acc:.0%}",
        f"- 答案正确率：{answer_acc:.0%}",
        f"- 转人工准确率：{hand_acc:.0%}（{len(hand)} 条计费类）",
        f"- 引用正确率（章节级）：{cite_acc:.0%}",
        f"- 数字可溯源率：{num_acc:.0%}",
        f"- 平均耗时：{avg_s:.2f}s",
        "", "## 失败样本", "",
        "| id | 问题 | 期望意图 | 实际 | 答案 | 引用 | 数字 |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        bad = (not r["intent_ok"]) or (not r["answer_ok"]) or (not r["cite_ok"]) \
            or (not r["num_ok"]) or (r["handoff_ok"] is False)
        if not bad:
            continue
        lines.append(f"| {r['id']} | {r['q'][:18]} | {r['want']} | {r['got']} | "
                     f"{'✓' if r['answer_ok'] else '✗'} | {'✓' if r['cite_ok'] else '✗'} | "
                     f"{'✓' if r['num_ok'] else '✗'} |")

    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    run()
