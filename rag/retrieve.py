"""检索：向量 + BM25 双路召回，RRF 融合，再用 cross-encoder 精排。

为什么要两路：向量擅长「意思相近」，BM25 擅长「字面精确」（型号、错误码、数字）。
融合只比排名不比分数，因为两边的分数量纲根本不同。
"""
import re
from functools import lru_cache

from rank_bm25 import BM25Okapi

import config
from rag.index import collection

_ranker = None


def tokenize(text: str):
    """中文没空格，按「字 + 二元组」切，BM25 才有得比。"""
    han = re.findall(r"[\u4e00-\u9fff]", text)
    words = re.findall(r"[a-z0-9_]+", text.lower())
    bigrams = ["".join(han[i:i + 2]) for i in range(len(han) - 1)]
    return words + han + bigrams


@lru_cache(maxsize=1)
def _corpus(count: int):
    data = collection().get(include=["documents", "metadatas"])
    docs = data["documents"] or []
    metas = dict(zip(docs, data["metadatas"] or []))
    bm25 = BM25Okapi([tokenize(d) for d in docs]) if docs else None
    return docs, metas, bm25


def vector_hits(query: str, k: int):
    res = collection().query(query_texts=[query], n_results=k)
    docs = res["documents"][0] if res["documents"] else []
    metas = res["metadatas"][0] if res["metadatas"] else []
    return list(zip(docs, metas))


def bm25_hits(query: str, k: int):
    docs, _, bm25 = _corpus(collection().count())
    if not bm25:
        return []
    return [(d, {}) for d in bm25.get_top_n(tokenize(query), docs, n=k)]


def hybrid(query: str, k: int = config.TOP_K):
    """两路召回 + RRF 融合。"""
    vec = vector_hits(query, k)
    bm = bm25_hits(query, k)

    # 全量 metadata 打底，再用本次向量命中的覆盖（后者更新）
    _, meta_of, _ = _corpus(collection().count())
    meta_of.update(dict(vec))

    score = {}
    for rank, (d, _) in enumerate(vec, 1):
        score[d] = score.get(d, 0) + 1 / (config.RRF_K + rank)
    for rank, (d, _) in enumerate(bm, 1):
        score[d] = score.get(d, 0) + 1 / (config.RRF_K + rank)

    merged = sorted(score, key=score.get, reverse=True)[:k]
    return [(d, meta_of.get(d, {})) for d in merged]


def _reranker():
    global _ranker
    if _ranker is None:
        from sentence_transformers import CrossEncoder
        _ranker = CrossEncoder(config.RERANK_MODEL)
    return _ranker


def search(query: str, top: int = config.RERANK_TOP):
    """对外只暴露这一个函数：给问题，返回精排后的 [(文本, metadata)]。"""
    cands = hybrid(query)
    if not cands:
        return []
    scores = _reranker().predict([(query, d) for d, _ in cands])
    order = sorted(zip(cands, scores), key=lambda x: -x[1])[:top]
    return [(d, m) for (d, m), _ in order]


if __name__ == "__main__":
    for text, meta in search("单个文件最大多少 MB"):
        print(f"[{meta.get('file')} · {meta.get('section')}]")
        print("  ", text[:80].replace("\n", " "))
