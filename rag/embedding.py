"""向量化后端：本地模型 / 智谱 API，切换只改 config.EMBED_BACKEND。

chroma 只要求一个可调用对象：给一批文本，返回一批等长向量。
"""
import os

import httpx

import config


class _Base:
    """chroma 1.x 要的是 embed_query / embed_documents，不是单纯的 __call__。"""

    def __call__(self, input):
        raise NotImplementedError

    def embed_query(self, input):
        return self(input)

    def embed_documents(self, input):
        return self(input)

    def name(self) -> str:
        return type(self).__name__


class LocalEmbedding(_Base):
    """本地 sentence-transformers，离线可用。"""

    def __init__(self, model_name: str = config.EMBED_MODEL):
        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer(model_name)

    def __call__(self, input):
        vecs = self.model.encode(list(input), normalize_embeddings=True, batch_size=16)
        return [v.tolist() for v in vecs]

    def name(self) -> str:
        return f"local:{config.EMBED_MODEL}"


class ZhipuEmbedding(_Base):
    """智谱 embedding-3：0.5 元/百万 token，维度可自选。"""

    URL = "https://open.bigmodel.cn/api/paas/v4/embeddings"

    def __init__(self, dim: int = config.EMBED_DIM):
        self.dim = dim
        self.key = os.getenv("ZHIPU_API_KEY")
        if not self.key:
            raise RuntimeError("缺少 ZHIPU_API_KEY，请在 .env 里配置")

    def __call__(self, input):
        texts = list(input)
        out = []
        for i in range(0, len(texts), 64):          # 官方限制：单次最多 64 条
            batch = texts[i:i + 64]
            r = httpx.post(
                self.URL,
                headers={"Authorization": f"Bearer {self.key}"},
                json={"model": "embedding-3", "input": batch, "dimensions": self.dim},
                timeout=60,
            )
            r.raise_for_status()
            out += [d["embedding"] for d in r.json()["data"]]
        return out

    def name(self) -> str:
        return f"zhipu:embedding-3:{self.dim}"


def get_embedding():
    if config.EMBED_BACKEND == "zhipu":
        return ZhipuEmbedding()
    return LocalEmbedding()

