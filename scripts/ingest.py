"""建索引：python scripts/ingest.py [--rebuild]"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import config
from rag.index import ingest

if __name__ == "__main__":
    rebuild = "--rebuild" in sys.argv
    n = ingest(rebuild=rebuild)
    print(f"入库 {n} 块 → {config.CHROMA_DIR}")
    print(f"集合：{config.COLLECTION}　向量后端：{config.EMBED_BACKEND}")
