"""语料级 BM25 词面召回。

与精排里的「候选内 IDF-BM25」不同，这里在全语料（1440 个片段）统计 IDF：
`exclude_unset`、`max_body_size`、`openapi_tags` 这类稀有词才有真正的区分度，
从而把「向量召回没排进 top-20、但用户原词就在正文里」的片段捞进候选池。

懒加载 + 依赖注入，便于单测用假 store 替换。
"""
from __future__ import annotations

import math
from collections import Counter, defaultdict

from app.services.text_tokens import tokenize
from app.services.vector_store import SearchHit, VectorStore


class BM25Index:
    def __init__(self, store: VectorStore, k1: float = 1.2, b: float = 0.75):
        self.store = store
        self.k1 = k1
        self.b = b
        self._built_count = -1
        self._ids: list[str] = []
        self._hits: list[SearchHit] = []
        self._tf: list[Counter] = []
        self._dl: list[int] = []
        self._postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        self._idf: dict[str, float] = {}
        self._avg_len = 0.0

    # ---------- 构建 ----------
    def _ensure(self) -> None:
        n = self.store.count()
        if n == self._built_count and self._built_count >= 0:
            return
        data = self.store.collection.get(include=["documents", "metadatas"])
        self._ids = list(data["ids"])
        self._hits = [SearchHit(chunk_id=cid, doc_id=(meta or {}).get("doc_id", ""),
                                title=(meta or {}).get("title", ""), text=doc or "", score=0.0)
                      for cid, doc, meta in zip(data["ids"], data["documents"], data["metadatas"])]
        self._tf, self._dl, self._postings = [], [], defaultdict(list)
        df = Counter()
        for idx, h in enumerate(self._hits):
            toks = tokenize(h.title) * 2 + tokenize(h.text)   # 标题是主题信号，权重 ×2
            tf = Counter(toks)
            self._tf.append(tf)
            self._dl.append(len(toks))
            for t, f in tf.items():
                self._postings[t].append((idx, f))
                df[t] += 1
        n_docs = max(len(self._hits), 1)
        self._avg_len = sum(self._dl) / n_docs
        self._idf = {t: math.log(1 + (n_docs - c + 0.5) / (c + 0.5)) for t, c in df.items()}
        self._built_count = n

    def invalidate(self) -> None:
        self._built_count = -1

    # ---------- 查询 ----------
    def search(self, query: str, k: int = 20, doc_id: str | None = None) -> list[SearchHit]:
        self._ensure()
        q = list({t for t in tokenize(query, query_side=True) if t in self._postings})
        if not q:
            return []
        scores: dict[int, float] = {}
        for t in q:
            idf = self._idf.get(t, 0.0)
            if idf <= 0:
                continue
            for idx, f in self._postings[t]:
                if doc_id and self._hits[idx].doc_id != doc_id:
                    continue
                dl = self._dl[idx]
                denom = f + self.k1 * (1 - self.b + self.b * dl / max(self._avg_len, 1.0))
                scores[idx] = scores.get(idx, 0.0) + idf * f * (self.k1 + 1) / denom
        best = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)[:k]
        return [SearchHit(chunk_id=self._hits[i].chunk_id, doc_id=self._hits[i].doc_id,
                          title=self._hits[i].title, text=self._hits[i].text, score=round(s, 6))
                for i, s in best]

    def search_ranked(self, query: str, k: int = 20, doc_id: str | None = None) -> dict[str, int]:
        """返回 chunk_id → 名次（1 起），给 RRF 用。"""
        return {h.chunk_id: r for r, h in enumerate(self.search(query, k, doc_id), 1)}
