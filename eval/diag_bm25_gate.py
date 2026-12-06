"""诊断：混合召回下，BM25-only 候选的向量相似度分布。用于判断能否给词面召回的候选设一个向量分下限。"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.config import settings  # noqa: E402
from app.services.bm25_index import BM25Index  # noqa: E402
from app.services.embedder import Embedder  # noqa: E402
from app.services.vector_store import VectorStore  # noqa: E402

settings.hybrid_recall = True
QS = {
    12: "如何用 Pydantic 模型接收 JSON 请求体？",
    82: "FastAPI() 构造函数里可以设置哪些元数据参数（title、description 等）？",
    138: "FastAPI 内置的会话语义管理和登录认证（session middleware）怎么开启？",
    148: "FastAPI 内置的 OpenAPI 文档访问密码保护（docs 密码）怎么配置？",
    13: "如何给请求体字段增加校验，例如价格 price 必须大于 0？",
}


def main() -> None:
    store = VectorStore()
    bm = BM25Index(store)
    emb = Embedder()
    for qid, q in QS.items():
        q_emb = emb.embed_one(q)
        vec = store.query(q_emb, n=settings.recall_k)
        bm_hits = bm.search(q, k=settings.recall_k)
        vec_ids = {h.chunk_id for h in vec}
        extra = [h for h in bm_hits if h.chunk_id not in vec_ids]
        sims = store.scores_for(q_emb, [h.chunk_id for h in extra]) if extra else {}
        print(f"\n#{qid} {q}")
        print(f"  向量 top1 分 {vec[0].score:.3f}（{vec[0].doc_id}）")
        for h in extra[:6]:
            print(f"  [BM25-only] sim={sims.get(h.chunk_id, 0):.3f}  {h.doc_id}  {h.text[:50]!r}")


if __name__ == "__main__":
    main()
