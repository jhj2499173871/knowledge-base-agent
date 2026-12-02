"""全局配置：路径、模型、阈值都在这儿，改一个地方就够了。"""
import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).parent
load_dotenv(ROOT / ".env")

# 本地模型复用「学习存档」里已下载的缓存，避免重复下载
os.environ.setdefault("HF_HOME", str(ROOT.parent / "学习存档" / "每日练习" / ".hf"))
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
# 模型都在本地了，就别再联网查版本（否则会卡在镜像限流上）；要下新模型改成 "0"
os.environ.setdefault("HF_HUB_OFFLINE", "1")

DATA_DIR = ROOT / "data" / "docs"
CHROMA_DIR = ROOT / ".chroma"

# ---- 向量化 ----
EMBED_BACKEND = "local"              # local | zhipu
EMBED_MODEL = "BAAI/bge-small-zh-v1.5"
EMBED_DIM = 512                      # 仅 zhipu 生效；local 由模型决定
RERANK_MODEL = "BAAI/bge-reranker-base"

# ---- 对话模型 ----
CHAT_MODEL = "deepseek-flash"
BASE_URL = "https://api.deepseek.com"

# ---- 检索参数 ----
CHUNK_SIZE = 500
CHUNK_OVERLAP = 80
TOP_K = 10                           # 每路先召回多少
RERANK_TOP = 5                       # 精排后留几条
RRF_K = 60                           # RRF 常数，越大越看重「多路共识"

COLLECTION = f"docs_{EMBED_BACKEND}_{EMBED_DIM if EMBED_BACKEND == 'zhipu' else EMBED_MODEL.split('/')[-1]}"
