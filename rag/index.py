"""入库：按 Markdown 标题切块 → 向量化 → 写进 chroma。

为什么按标题切？因为这些文档本身就是「## 一、产品定位」这种结构，
跟着结构切，每块语义完整；按固定字数切会把一条规则劈成两半。
"""
import hashlib
import re
from pathlib import Path

import chromadb

import config
from rag.embedding import get_embedding

_embedding = None
_client = None


def embedding():
    global _embedding
    if _embedding is None:
        _embedding = get_embedding()
    return _embedding


def collection():
    global _client
    if _client is None:
        _client = chromadb.PersistentClient(path=str(config.CHROMA_DIR))
    return _client.get_or_create_collection(
        name=config.COLLECTION,
        embedding_function=embedding(),
        metadata={"hnsw:space": "cosine"},
    )


def _split_long(text: str, size: int, overlap: int):
    """过长的段落按句号切开，保留 overlap。"""
    sents = re.split(r"(?<=[。！？!?])", text)
    buf = ""
    for s in filter(None, sents):
        if len(buf) + len(s) <= size:
            buf += s
        else:
            if buf:
                yield buf
            buf = (buf[-overlap:] if overlap else "") + s
    if buf:
        yield buf


def chunks_of(text: str):
    """按标题切段；每段过长再按句切。返回 (section, chunk)。"""
    section, buf = "开头", []
    for line in text.splitlines():
        m = re.match(r"^#{1,4}\s+(.*)$", line)
        if m:
            if "".join(buf).strip():
                yield from _emit(section, "\n".join(buf))
            section, buf = m.group(1).strip(), []
        else:
            buf.append(line)
    if "".join(buf).strip():
        yield from _emit(section, "\n".join(buf))


def _emit(section: str, body: str):
    body = body.strip()
    if len(body) <= config.CHUNK_SIZE:
        yield section, body
    else:
        for piece in _split_long(body, config.CHUNK_SIZE, config.CHUNK_OVERLAP):
            yield section, piece.strip()


def ingest(rebuild: bool = False) -> int:
    col = collection()
    if rebuild:
        _client.delete_collection(config.COLLECTION)
        col = collection()

    ids, docs, metas = [], [], []
    for path in sorted(config.DATA_DIR.glob("*.md")):
        text = path.read_text(encoding="utf-8")
        for i, (section, chunk) in enumerate(chunks_of(text)):
            ids.append(f"{path.name}#{i}")
            docs.append(chunk)
            metas.append({"file": path.name, "section": section, "idx": i})

    if not ids:
        return 0
    col.upsert(ids=ids, documents=docs, metadatas=metas)
    return len(ids)


if __name__ == "__main__":
    print("入库块数：", ingest(rebuild=True))
