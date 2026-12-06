"""构建索引：python scripts/build_index.py [--reset]"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.logging_conf import setup_logging  # noqa: E402
from app.services.ingest import IngestService  # noqa: E402


def main() -> None:
    setup_logging()
    os.chdir(ROOT)  # 保证 Chroma 相对路径、日志与数据目录都以项目根为基准
    ap = argparse.ArgumentParser()
    ap.add_argument("--reset", action="store_true", help="清空向量库后重建")
    ap.add_argument("--paths", nargs="*", help="只处理指定文件/目录")
    args = ap.parse_args()

    svc = IngestService()
    res = svc.ingest_paths(args.paths, reset=args.reset)
    print(json.dumps({k: v for k, v in res.items() if k != "docs"}, ensure_ascii=False, indent=2))
    print(f"documents={res['documents']} chunks={res['chunks']} seconds={res['seconds']}")

    # 落盘自检：释放写入句柄并等待 HNSW 后台刷盘，再用全新客户端重新打开并查询
    import gc
    import time
    del svc
    gc.collect()
    time.sleep(5)
    verify_index()


def verify_index() -> None:
    from app.config import settings
    from app.services.vector_store import VectorStore

    store = VectorStore()  # 使用 resolve_chroma_path 处理后的路径重新打开
    col = store.collection
    n = col.count()
    emb = next(iter(col.get(limit=1, include=["embeddings"])["embeddings"]))
    hits = col.query(query_embeddings=[list(emb)], n_results=2)["ids"][0]
    # 确认 HNSW 二进制文件已真正写到磁盘
    bins = sorted(p.name for p in settings.chroma_path.rglob("*.bin"))
    print(f"verify ok: path={store.path} count={n} top2={hits} hnsw_files={bins}")
    if n == 0 or not bins:
        sys.exit("索引未完整落盘（缺少 HNSW 文件），请重新运行 build_index.py")


if __name__ == "__main__":
    main()
