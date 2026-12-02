"""图的节点：每个节点只做一件事，返回要合并进 State 的字段。"""
import json
import re

import config
from llm import chat
from rag.retrieve import search

ROUTER = """判断用户问题的意图，只输出 JSON，不要解释：
{"intent": "咨询|计费|闲聊", "need_retrieval": true|false}

示例：
问：单个文件最大多少 MB？ → {"intent": "咨询", "need_retrieval": true}
问：预算上限最小可以设多少？ → {"intent": "咨询", "need_retrieval": true}
问：上传报 4003 怎么办？ → {"intent": "咨询", "need_retrieval": true}
问：接口返回 4029 是什么意思？ → {"intent": "咨询", "need_retrieval": true}
问：发票怎么开？ → {"intent": "计费", "need_retrieval": false}
问：你好呀 → {"intent": "闲聊", "need_retrieval": false}

判定规则：
- 需要查文档才能回答的（参数取值、用法、错误码、故障排查）→ 咨询，true
- 只有索要价格、报价、发票、退款、合同条款 → 计费，false
- 寒暄、与业务无关 → 闲聊，false"""

ANSWER = """严格依据下面的资料回答。规则：
1. 每个结论后标注来源，格式 [文件名 · 章节]，只能用资料块开头给出的标签
2. 资料中没有依据时，只回答「资料中未提及」，禁止推测；
   若有部分依据，先给出有依据的部分，再说明缺什么
3. 不要使用资料以外的知识
4. 若问题是在追问上一轮（如「哪份文档」「它指什么」），可以参考「之前的对话」
   里记录的问答与来源作答，不要因为本轮资料没写就拒答
5. 不要输出 [文件名] 或 [文件名 p.页码] 这类占位符，那是格式示例，不是引用

资料：
{context}"""

REWRITE = """把下面的问题改写成更适合检索的短查询，只输出查询本身，不要解释。
保留专有名词和数字。原问题：{q}"""


# ---------------------------------------------------------------- 路由
# 计费类先看关键词：规则能判准的，不花一次模型调用
CHARGING_WORDS = ("发票", "退款", "报价", "价格", "多少钱", "额度", "计费", "账期", "合同")
TROUBLE_WORDS = ("报错", "失败", "异常", "卡住", "排查", "无法")
GREETING_WORDS = ("你好", "您好", "hi", "hello", "在吗", "谢谢", "再见", "哈喽")


def router(state):
    q = state["question"]
    if any(w in q.lower() for w in GREETING_WORDS):
        print(f"  [router] 命中寒暄词 → intent=闲聊")
        return {"intent": "闲聊", "need_retrieval": False}
    if any(w in q for w in CHARGING_WORDS):
        print(f"  [router] 命中计费关键词 → intent=计费")
        return {"intent": "计费", "need_retrieval": False}
    if re.search(r"报\s*[45]\d{2}", q) or any(w in q for w in TROUBLE_WORDS):
        print(f"  [router] 命中故障关键词 → intent=咨询（需检索）")
        return {"intent": "咨询", "need_retrieval": True}

    print("  [router] 判断意图…")
    text, _ = chat([{"role": "user", "content": ROUTER + "\n\n问题：" + q}],
                   temperature=0, max_tokens=100)
    try:
        data = json.loads(re.search(r"\{.*\}", text, re.S).group(0))
        intent = str(data.get("intent", "咨询"))
        need = bool(data.get("need_retrieval", True))
    except Exception:
        intent, need = "咨询", True          # 解析失败就按最保守的处理
    print(f"  [router] intent={intent} need_retrieval={need}")
    return {"intent": intent, "need_retrieval": need}


# ---------------------------------------------------------------- 不检索的出口
def reply_short(state):
    print("  [reply_short] 闲聊，直接答")
    text, _ = chat([{"role": "user", "content": state["question"]}], max_tokens=200)
    return {"answer": text, "needs_human": False, "critique": "", "answer_tries": 1}


def handoff(state):
    print("  [handoff] 转人工")
    return {"answer": "这个问题涉及计费/合同条款，需要人工确认，已为你转接商务同事。",
            "needs_human": True, "critique": "", "answer_tries": 1}


# ---------------------------------------------------------------- 检索
def retrieve(state):
    q = state["question"]
    hits = search(q)
    tries = 1
    while tries < 2 and len(hits) < 2:              # 召回太少 → 改写再查一次
        print(f"  [retrieve] 只召回 {len(hits)} 条，改写查询…")
        text, _ = chat([{"role": "user", "content": REWRITE.format(q=q)}],
                       temperature=0, max_tokens=60)
        q = text.strip() or q
        hits = search(q)
        tries += 1
    print(f"  [retrieve] query={q!r} 命中 {len(hits)} 条，尝试 {tries} 次")
    return {"query": q, "hits": hits, "retrieve_tries": tries}


# ---------------------------------------------------------------- 生成
def answer(state):
    context = "\n\n".join(
        f"[{m.get('file')} · {m.get('section')}]\n{t}" for t, m in state["hits"])
    messages = [{"role": "system", "content": ANSWER.format(context=context)}]

    # 多轮：把前几轮带进来，才听得懂「那它呢」
    history = (state.get("history") or [])[-3:]
    if history:
        messages.append({"role": "user",
                         "content": "之前的对话（用于理解指代）：\n" + "\n".join(history)})

    messages.append({"role": "user", "content": state["question"]})
    text, usage = chat(messages, temperature=0, max_tokens=1200)
    if not text.strip():                     # 预算被「思考」吃光了，加大预算重来一次
        print("  [answer] 输出为空（可能被截断），加预算重试")
        text, usage = chat(messages, temperature=0, max_tokens=2400)
    n = state.get("answer_tries", 0) + 1
    print(f"  [answer] 第 {n} 次生成，{usage.completion_tokens} 输出 token，"
          f"历史 {len(history)} 轮")
    return {"answer": text, "answer_tries": n}


def remember(state):
    """把这一轮问答记进历史（只在成功出口调用一次，避免重答时重复）。"""
    files = sorted({m.get("file") for _, m in state.get("hits", []) if m.get("file")})
    src = ("（来源：" + "、".join(files) + "）") if files else ""
    line = f"问：{state['question']}\n答：{(state.get('answer') or '')[:200]}{src}"
    return {"history": [line]}


# ---------------------------------------------------------------- 自检
# 引用要精确到「文件 · 章节」；数字必须能在资料里找到
CITE = re.compile(r"\[([^\[\]·]+?)\s*·\s*([^\[\]]+?)\]")
NUM = re.compile(r"(\d+(?:[.,]\d+)?)\s*(MB|GB|TB|%|天|秒|分钟|元|份|万|字)")


def _norm_num(s: str) -> str:
    return s.replace(",", "")


def critic(state):
    """三条硬规则：引用真实、章节真实、数字有据。都不用模型。"""
    text, hits = state["answer"], state["hits"]
    files = {m.get("file") for _, m in hits}
    pairs = {(str(m.get("file")), str(m.get("section") or "").strip()) for _, m in hits}
    corpus = "\n".join(t for t, _ in hits)
    refusal = any(k in text for k in ("未提及", "没有相关", "无法回答", "没有找到"))

    cited = {(f.strip(), s.strip()) for f, s in CITE.findall(text)}
    cited_files = {f for f, _ in cited} | set(re.findall(r"\[([^\[\]·]+?)\]", text))

    missing_num = [f"{n}{u}" for n, u in NUM.findall(text)
                   if _norm_num(n) not in _norm_num(corpus)]

    if cited_files - files:
        why = f"引用了检索结果里没有的来源：{cited_files - files}"
    elif cited - pairs:
        why = f"引用了不存在的章节：{cited - pairs}"
    elif missing_num:
        why = f"回答里的数字在资料中找不到：{missing_num}"
    elif hits and not cited and not refusal:      # 拒答本来就不带引用
        why = "有资料却没标任何来源"
    else:
        why = ""
    print(f"  [critic] {'通过' if not why else why}")
    return {"critique": why, "needs_human": state.get("needs_human", False)}


# ---------------------------------------------------------------- 条件边
def route_after_router(state):
    if state["intent"] == "闲聊":
        return "reply_short"
    if state["intent"] == "计费":
        return "handoff"
    return "retrieve"


def route_after_critic(state):
    if state["critique"] and state.get("answer_tries", 1) < 2:
        return "answer"
    return "remember"
