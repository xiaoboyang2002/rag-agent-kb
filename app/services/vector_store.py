"""向量库：ChromaDB 本地持久化（替代 pgvector，无需 Docker）。"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import chromadb

from app.config import settings
from app.logging_conf import get_logger

log = get_logger(__name__)

COLLECTION = "kb_chunks"


def resolve_chroma_path(path: Path) -> str:
    """ChromaDB 1.x（Windows）在含非 ASCII 字符的绝对路径下无法把 HNSW 索引落盘（只写 sqlite）。
    处理策略：ASCII 绝对路径直接用；否则优先用相对当前工作目录的 ASCII 相对路径；
    仍不行则退回到用户本地目录并打印警告。"""
    s = str(path)
    if s.isascii():
        return s
    try:
        rel = os.path.relpath(s)
    except ValueError:
        rel = s
    if rel.isascii():
        return rel
    fallback = Path(os.environ.get("LOCALAPPDATA") or Path.home()) / "rag-agent-kb" / "chroma"
    log.warning("Chroma 路径 %s 含非 ASCII 字符且无法转为相对路径，改用 %s", s, fallback)
    return str(fallback)


@dataclass
class SearchHit:
    chunk_id: str
    doc_id: str
    title: str
    text: str
    score: float   # 相似度，越大越相关
    rrf: float | None = None   # 混合召回时的 RRF 融合分（仅用于候选池排序）


class VectorStore:
    def __init__(self, path: str | Path | None = None):
        p = Path(path) if path else settings.chroma_path
        p.mkdir(parents=True, exist_ok=True)
        self.path = resolve_chroma_path(p)
        self.client = chromadb.PersistentClient(path=self.path)
        self.collection = self.client.get_or_create_collection(
            name=COLLECTION, metadata={"hnsw:space": "cosine"}
        )

    def add(self, ids: list[str], embeddings: list[list[float]],
            documents: list[str], metadatas: list[dict]) -> None:
        for i in range(0, len(ids), 256):
            self.collection.add(
                ids=ids[i:i + 256],
                embeddings=embeddings[i:i + 256],
                documents=documents[i:i + 256],
                metadatas=metadatas[i:i + 256],
            )

    def query(self, embedding: list[float], n: int, where: dict | None = None) -> list[SearchHit]:
        res = self.collection.query(query_embeddings=[embedding], n_results=n, where=where)
        hits: list[SearchHit] = []
        for cid, doc, meta, dist in zip(
            res["ids"][0], res["documents"][0], res["metadatas"][0], res["distances"][0]
        ):
            hits.append(SearchHit(
                chunk_id=cid, doc_id=meta.get("doc_id", ""), title=meta.get("title", ""),
                text=doc or "", score=1.0 - float(dist),
            ))
        return hits

    def count(self) -> int:
        return self.collection.count()

    def scores_for(self, embedding: list[float], ids: list[str]) -> dict[str, float]:
        """取指定片段已存的向量，和查询向量算余弦相似度（与 query() 的 1-distance 口径一致）。
        用于给「只被词面召回捞进来、不在向量 top-k」的候选补上真实的向量分，避免精排把它们当成最低分。"""
        if not ids:
            return {}
        res = self.collection.get(ids=ids, include=["embeddings"])
        import numpy as np

        q = np.asarray(embedding, dtype=float)
        q = q / (np.linalg.norm(q) + 1e-9)
        out: dict[str, float] = {}
        for cid, emb in zip(res["ids"], res["embeddings"]):
            e = np.asarray(emb, dtype=float)
            out[cid] = float(q @ (e / (np.linalg.norm(e) + 1e-9)))
        return out

    def delete_doc(self, doc_id: str) -> None:
        self.collection.delete(where={"doc_id": doc_id})

    def reset(self) -> None:
        self.client.delete_collection(COLLECTION)
        self.collection = self.client.get_or_create_collection(
            name=COLLECTION, metadata={"hnsw:space": "cosine"}
        )
