"""精排（Rerank）。

三种模式：
- none         不精排，直接用向量召回顺序
- hybrid       向量分 + IDF 加权 BM25 线性融合，完全离线、确定性，默认
- crossencoder 用 sentence-transformers 的 bge-reranker-v2-m3（需自行安装并下载模型）

hybrid 的设计要点（v2，针对泛词误召回修复）：
- BM25 带 IDF：在候选集内统计词频，出现在 >60% 候选里的词（json / pydantic / 单个常用汉字）权重归零，
  只有真正有区分度的词（exclude_unset、multipart、websockets…）才会推动重排。
- 中文按「单字 + 相邻双字」切分，查询侧去掉虚词；标题命中的词权重 ×2。
- 向量分权重 0.7、词面分权重 0.3；当候选间没有任何有区分度的词面重叠时，顺序完全等同于纯向量召回。
"""
from __future__ import annotations

import math
from collections import Counter

from app.config import settings
from app.services.text_tokens import tokenize as _tokens
from app.services.vector_store import SearchHit

_IDF_CUTOFF = 0.6   # 词频超过候选集这个比例的词视为无区分度


def _bm25_idf(query_tokens: list[str], docs: list[list[str]], k1: float = 1.2, b: float = 0.75) -> list[float]:
    """候选集内 IDF 加权的 BM25。返回每篇文档的得分（无区分度词全部贡献为 0）。"""
    n = len(docs)
    if n == 0 or not query_tokens:
        return [0.0] * n
    q_set = set(query_tokens)
    df = Counter()
    for d in docs:
        df.update(set(d) & q_set)
    idf: dict[str, float] = {}
    for t in q_set:
        if df[t] / n > _IDF_CUTOFF:
            idf[t] = 0.0
        else:
            idf[t] = math.log((n + 1) / (df[t] + 0.5))
    avg_len = sum(len(d) for d in docs) / n
    scores = []
    for d in docs:
        tf = Counter(d)
        dl = len(d)
        s = 0.0
        for t in q_set:
            f = tf.get(t, 0)
            if f == 0 or idf[t] == 0.0:
                continue
            s += idf[t] * f * (k1 + 1) / (f + k1 * (1 - b + b * dl / max(avg_len, 1.0)))
        scores.append(s)
    return scores


class Reranker:
    def __init__(self, mode: str | None = None):
        self.mode = (mode or settings.rerank_mode).lower()
        self._ce = None

    # ---------- public ----------
    def rerank(self, query: str, hits: list[SearchHit], top_k: int) -> list[SearchHit]:
        if self.mode == "none" or len(hits) <= 1:
            return hits[:top_k]
        if self.mode == "crossencoder":
            return self._rerank_ce(query, hits, top_k)
        return self._rerank_hybrid(query, hits, top_k)

    # ---------- hybrid ----------
    def _rerank_hybrid(self, query: str, hits: list[SearchHit], top_k: int) -> list[SearchHit]:
        q = _tokens(query, query_side=True)
        # 标题命中的词权重 ×2：标题是最强的主题信号
        docs = [_tokens(h.title) * 2 + _tokens(h.text) for h in hits]
        bm25 = _bm25_idf(q, docs)
        max_bm25 = max(bm25) if bm25 else 0.0
        vec = [h.score for h in hits]
        v_min, v_max = min(vec), max(vec)
        # 向量分：软跨度归一化（跨度下限调小，避免压缩掉真实的向量差异）
        v_span = max(v_max - v_min, 0.05)

        rescored = []
        for h, bm, v in zip(hits, bm25, vec):
            v_norm = (v - v_min) / v_span
            bm_norm = (bm / max_bm25) if max_bm25 > 0 else 0.0
            fused = 0.7 * v_norm + 0.3 * bm_norm
            rescored.append(SearchHit(chunk_id=h.chunk_id, doc_id=h.doc_id, title=h.title,
                                      text=h.text, score=round(fused, 6)))
        rescored.sort(key=lambda x: x.score, reverse=True)
        return rescored[:top_k]

    # ---------- cross encoder ----------
    def _rerank_ce(self, query: str, hits: list[SearchHit], top_k: int) -> list[SearchHit]:
        if self._ce is None:
            try:
                from sentence_transformers import CrossEncoder  # type: ignore
                self._ce = CrossEncoder("BAAI/bge-reranker-v2-m3")
            except Exception as exc:  # pragma: no cover
                raise RuntimeError(
                    "crossencoder 模式需要 pip install sentence-transformers，"
                    "并能访问 HuggingFace 下载 BAAI/bge-reranker-v2-m3"
                ) from exc
        pairs = [[query, h.text[:1024]] for h in hits]
        scores = self._ce.predict(pairs)
        for h, s in zip(hits, scores):
            h.score = float(s)
            h.score = 1 / (1 + math.exp(-h.score))  # sigmoid 归一化到 0-1
        hits.sort(key=lambda x: x.score, reverse=True)
        return hits[:top_k]
