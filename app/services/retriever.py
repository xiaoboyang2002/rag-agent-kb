"""检索链路：查询扩展(中→英术语) → 混合召回(向量 ∪ 语料级BM25, RRF 融合) → 精排 → TOP_K。

为什么要有混合召回：
    精排只能在「候选池」内重排。如果正确片段压根没进向量 top-20（中文问题 vs 英文文档、
    或者问法用词和正文用词对不上），再好的精排也救不回来。语料级 BM25 用全语料 IDF，
    能把「用户原词就在正文里」的片段直接捞进候选池，这是精排真正能生效的前提。
"""
from __future__ import annotations

from app.config import settings
from app.logging_conf import get_logger
from app.services.bm25_index import BM25Index
from app.services.embedder import Embedder
from app.services.query_expander import expand_query
from app.services.reranker import Reranker
from app.services.vector_store import SearchHit, VectorStore

log = get_logger(__name__)


class Retriever:
    def __init__(self, store: VectorStore | None = None, embedder: Embedder | None = None,
                 reranker: Reranker | None = None, bm25: BM25Index | None = None):
        self.store = store or VectorStore()
        self.embedder = embedder or Embedder()
        self.reranker = reranker or Reranker()
        self._bm25 = bm25
        self._bm25_enabled = bm25 is not None

    @property
    def bm25(self) -> BM25Index:
        if self._bm25 is None:
            self._bm25 = BM25Index(self.store)
        return self._bm25

    def retrieve(self, query: str, top_k: int | None = None, rerank: bool = True,
                 doc_id: str | None = None, hybrid_recall: bool | None = None,
                 q_emb: list[float] | None = None) -> list[SearchHit]:
        top_k = top_k or settings.top_k
        hybrid = settings.hybrid_recall if hybrid_recall is None else hybrid_recall
        # 查询扩展只作用于词面通路（BM25），不改变向量召回，避免引入回归
        lex_query = expand_query(query) if settings.query_expansion else query
        q_emb = q_emb or self.embedder.embed_one(query)
        where = {"doc_id": doc_id} if doc_id else None
        pool = max(settings.recall_k, top_k)
        hits = [h for h in self.store.query(q_emb, n=pool, where=where) if h.doc_id]

        if hybrid:
            if not rerank or self.reranker.mode == "none":
                # 实测（150 题）：混合召回不配精排会跌 2.7pt——BM25 捞进来的噪声没人洗。
                log.warning("hybrid_recall=True 但未启用精排，召回噪声会挤掉正确片段，建议同时开 rerank")
            hits = self._fuse(q_emb, hits, lex_query, pool, doc_id)
            if not rerank or self.reranker.mode == "none":
                return hits[:top_k]

        if rerank and self.reranker.mode != "none":
            hits = self.reranker.rerank(lex_query, hits, top_k)
        return hits[:top_k]

    # ---------- 混合召回：向量 ∪ BM25，RRF 融合 ----------
    def _fuse(self, q_emb: list[float], vec_hits: list[SearchHit], lex_query: str,
              pool: int, doc_id: str | None) -> list[SearchHit]:
        bm_hits = self.bm25.search(lex_query, k=pool, doc_id=doc_id)
        ranks: dict[str, float] = {}
        keep: dict[str, SearchHit] = {}
        for lst in (vec_hits, bm_hits):
            for r, h in enumerate(lst, 1):
                ranks[h.chunk_id] = ranks.get(h.chunk_id, 0.0) + 1.0 / (settings.rrf_k + r)
                keep.setdefault(h.chunk_id, h)

        # 只在词面通路捞到的片段没有向量分：回查它已存的向量，算一个真实余弦分，
        # 否则精排会把它们当最低分直接丢掉（等于白捞）。
        missing = [cid for cid in keep if cid not in {h.chunk_id for h in vec_hits}]
        v_scores = self.store.scores_for(q_emb, missing) if missing else {}
        fused: list[SearchHit] = []
        for cid, h in keep.items():
            v = next((x.score for x in vec_hits if x.chunk_id == cid), v_scores.get(cid, 0.0))
            fused.append(SearchHit(chunk_id=cid, doc_id=h.doc_id, title=h.title, text=h.text,
                                   score=round(v, 6), rrf=round(ranks[cid], 6)))
        fused.sort(key=lambda h: h.rrf, reverse=True)   # type: ignore[attr-defined]
        return fused[:pool]
