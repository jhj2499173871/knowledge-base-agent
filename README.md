# 企业知识库 Agent

问内部文档（产品、部署、API、计费、运维），系统先判意图，再检索、带引用作答；
依据不足时明确说「未提及」，计费类问题直接转人工。支持多轮追问，检索能力同时以 MCP Server 暴露。

**一句话**：不是「能答」，而是**「知道自己什么时候不该答」**。

## 架构

```mermaid
graph TD
    start([用户提问]) --> router
    router -. 闲聊 .-> reply_short
    router -. 计费 .-> handoff
    router -. 咨询/报障 .-> retrieve
    retrieve --> answer --> critic
    critic -. 不合格，最多重答一次 .-> answer
    critic -. 通过 .-> remember
    reply_short --> remember
    handoff --> remember
    remember --> done([返回])
```

- **router**：先规则后模型。计费关键词、故障关键词直接命中，省一次调用
- **retrieve**：向量 + BM25 双路召回 → RRF 融合 → cross-encoder 精排；召回不足自动改写重查
- **answer**：强制引用，无依据只说「资料中未提及」；带最近 3 轮历史，能接「那它呢」
- **critic**：四条硬规则（来源存在、章节存在、数字有据、拒答豁免），不合格回边重答
- **remember**：统一出口，把这一轮问答与来源记进历史

## 快速开始

```bash
pip install -r requirements.txt
# 在 .env 里填 DEEPSEEK_API_KEY（用智谱向量再加 ZHIPU_API_KEY）

python scripts/ingest.py --rebuild        # 建索引（7 篇文档 → 45 块）
python -m uvicorn app.main:app --port 8011
# 打开 http://127.0.0.1:8011
```

命令行也能问：

```bash
python scripts/ask.py "单个文件最大多少 MB？"
python scripts/run_agent.py              # 跑五句话，看各自走了哪条路径
python eval/run.py                       # 跑 30 条评测，报告写到 reports/eval.md
```

把检索能力当成 MCP 工具用（可被 Claude Desktop / Cursor 接入）：

```bash
python -m mcp_server.server               # stdio 模式
```

## 评测结果（100 条标注集，`eval/cases.jsonl`，最近一次运行）

| 指标 | 数值 |
|---|---|
| 意图准确率 | **100%** |
| 答案正确率 | **96%** |
| 转人工准确率 | **100%**（15 条计费类） |
| 引用正确率（章节级） | **99%** |
| 数字可溯源率 | **100%** |
| 平均耗时 | **2.5s**（端到端，含检索与生成） |

> 复跑波动：同一批用例多次运行，意图 97%–100%、答案 96%–100%、引用 99%–100%、延迟 2.4–2.6s。
> 对外统一按保守口径写：**通过率 97%（96%–100%）、延迟 2.5s**。

样本分布：事实咨询 50、故障处置 20、计费转人工 15、闲聊 5、拒答 10（拒答混在咨询意图里）。

5 条失败样本中，3 条是同一题重跑结果不同（生成有抖动），2 条是检索没命中——
说明指标已经接近“这套系统的真实水平”，而不是“题目太简单”。

## 几个设计决定

| 决定 | 为什么 |
|---|---|
| 按 Markdown 标题切块，不按固定字数 | 文档本身是 `## 一、产品定位` 结构，跟着结构切语义完整 |
| 向量 + BM25 双路，RRF 融合 | 向量懂「意思相近」，BM25 懂「错误码、型号」；分数量纲不同，只能比排名 |
| 路由先规则后模型 | 规则能判准的不花 token；计费类不调模型，毫秒级返回（实测约 2ms） |
| critic 不用模型 | 四条确定性规则便宜、可解释；语义级蕴含留给以后 |
| 意图只留三类 | 报障和咨询走同一条链路（都检索），分开只会制造指标噪声，合并后反而更准 |
| 问答 temperature=0 | 可复现，评测才有意义 |
| 历史里存「问答 + 来源」 | 追问「这是哪份文档写的」能直接答，不用再检索 |

## 已知不足

1. **意图粒度**：报障已并入咨询（走同一链路），词表仍可能误判
2. **critic 只做确定性检查**：引用、章节、数字能查；语义级蕴含（同义改写也算支持）没做
3. **记忆只记最近 3 轮**，没有摘要，长对话会丢早期信息
4. **文档量小**：7 篇、45 块，规模上还不能证明扩展性
5. **生成有抖动**：同一题重跑偶尔结果不同（temperature=0 也不完全确定）

## 目录

```
config.py           路径/模型/阈值
llm.py              模型入口
rag/                切块、向量化、混合检索
agent/              LangGraph 图（state / nodes / graph）
app/                FastAPI + 单页（带会话）
mcp_server/         MCP Server（search_docs / read_page）
eval/               标注集与评测脚本
scripts/            ingest / ask / run_agent
```
