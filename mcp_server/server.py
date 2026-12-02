"""MCP Server：把检索能力暴露成标准工具，可被 Claude Desktop / Cursor 直接接入。

单独运行（stdio 模式）：
    python -m mcp_server.server
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from mcp.server.fastmcp import FastMCP

import config
from rag.retrieve import search

mcp = FastMCP("doc-search")

# 启动时把原文读进内存，read_page 才能 O(1) 返回
RAW = {p.name: p.read_text(encoding="utf-8") for p in config.DATA_DIR.glob("*.md")}


def list_docs() -> str:
    """列出知识库里的所有文档名。"""
    return json.dumps(sorted(RAW), ensure_ascii=False)


def search_docs(query: str, top_k: int = 5) -> str:
    """在内部文档中检索。凡是问文档内容、参数、错误码时必须调用本工具。

    Args:
        query: 检索词，保留用户原话中的专有名词
        top_k: 返回条数，默认 5
    """
    hits = search(query, top=top_k)
    if not hits:
        return "没有检索到相关内容"
    return "\n\n".join(f"[{m.get('file')} · {m.get('section')}]\n{t}" for t, m in hits)


def read_page(file: str, section: str | None = None) -> str:
    """读取某份文档的完整原文，或其中某一节。

    Args:
        file: 文档名，例如 01-产品概述.md
        section: 章节标题；不传则返回全文
    """
    text = RAW.get(file)
    if text is None:
        return "[未找到该文档]"
    if not section:
        return text
    lines, keep = text.splitlines(), []
    hit = False
    for line in lines:
        if line.startswith("#") and section in line:
            hit = True
        elif hit and line.startswith("#"):
            break
        if hit:
            keep.append(line)
    return "\n".join(keep) or "[未找到该章节]"


# 注册成 MCP 工具（函数本身仍可直接调用，方便测试）
mcp.add_tool(search_docs)
mcp.add_tool(read_page)


@mcp.resource("docs://list")
def docs_resource() -> str:
    """知识库文档清单（资源形式）。"""
    return list_docs()


if __name__ == "__main__":
    mcp.run()      # 默认 stdio；要远程改成 mcp.run(transport="sse")
