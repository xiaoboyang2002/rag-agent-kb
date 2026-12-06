"""检索链路单测：用假向量库 + 假 Embedder，不依赖 Ollama。"""
from app.services.reranker import Reranker
from app.services.retriever import Retriever
from app.services.vector_store import SearchHit

HITS = [
    SearchHit("a::0", "tutorial/path-params.md", "Path Parameters", "路径参数 item_id 类型转换与校验", 0.80),
    SearchHit("b::0", "tutorial/query-params.md", "Query Parameters", "查询参数 可选参数 默认值", 0.79),
    SearchHit("c::0", "tutorial/body.md", "Request Body", "请求体 Pydantic 模型", 0.78),
]


class FakeStore:
    def query(self, embedding, n, where=None):
        return HITS[:n]

    def count(self):
        return len(HITS)


class FakeEmbedder:
    def embed_one(self, text):
        return [0.0, 1.0]


def test_retrieve_without_rerank_keeps_vector_order():
    r = Retriever(store=FakeStore(), embedder=FakeEmbedder(), reranker=Reranker("none"))
    hits = r.retrieve("路径参数怎么校验", top_k=2, rerank=False)
    assert [h.doc_id for h in hits] == ["tutorial/path-params.md", "tutorial/query-params.md"]


def test_hybrid_rerank_promotes_lexical_match():
    r = Retriever(store=FakeStore(), embedder=FakeEmbedder(), reranker=Reranker("hybrid"))
    hits = r.retrieve("Pydantic 请求体是什么", top_k=1, rerank=True)
    # 向量分最低但词面完全命中，应被提到第一
    assert hits[0].doc_id == "tutorial/body.md"


def test_hybrid_scores_are_descending():
    r = Retriever(store=FakeStore(), embedder=FakeEmbedder(), reranker=Reranker("hybrid"))
    hits = r.retrieve("参数", top_k=3, rerank=True)
    scores = [h.score for h in hits]
    assert scores == sorted(scores, reverse=True)


def test_none_mode_passthrough():
    rr = Reranker("none")
    assert rr.rerank("x", HITS, 2) == HITS[:2]


def test_hybrid_ignores_terms_present_in_every_candidate():
    """泛词（所有候选都有）IDF 归零：只含泛词的查询不应改变向量顺序。"""
    r = Retriever(store=FakeStore(), embedder=FakeEmbedder(), reranker=Reranker("hybrid"))
    hits = r.retrieve("参数 参数 参数", top_k=3, rerank=True)
    assert [h.doc_id for h in hits] == ["tutorial/path-params.md", "tutorial/query-params.md", "tutorial/body.md"]


def test_hybrid_discriminative_term_wins_over_generic_match():
    """"Pydantic 模型 查询参数" 中 查询参数 只在 b 出现 → b 应被提前；模型 在 a/c 都出现不贡献。"""
    r = Retriever(store=FakeStore(), embedder=FakeEmbedder(), reranker=Reranker("hybrid"))
    hits = r.retrieve("Pydantic 模型 查询参数", top_k=1, rerank=True)
    assert hits[0].doc_id == "tutorial/query-params.md"


def test_query_expansion_appends_english_terms():
    from app.services.query_expander import expand_query
    q = expand_query("如何声明必填的查询参数？")
    assert q.startswith("如何声明必填的查询参数？") and "query parameters" in q
    assert expand_query("WebSocket 怎么定义") == "WebSocket 怎么定义"  # 无命中则原样返回


# ---------- 混合召回（向量 ∪ 语料级 BM25）----------

class _FakeCollection:
    """只实现 BM25Index 需要的 collection.get(include=...)。"""

    def get(self, include=None):
        return {
            "ids": [h.chunk_id for h in ALL_HITS],
            "documents": [h.text for h in ALL_HITS],
            "metadatas": [{"doc_id": h.doc_id, "title": h.title} for h in ALL_HITS],
            "embeddings": [[1.0, 0.0]] * len(ALL_HITS),
        }


# 「exclude_unset」只在最后一个片段里出现，且它不在向量 top-3（模拟“正确文档没进向量候选池”）
ALL_HITS = HITS + [
    SearchHit("d::0", "tutorial/body-updates.md", "Body Updates",
              "PATCH 部分更新时用 exclude_unset 取出客户端传入的字段", 0.70),
]


class FakeStoreWithBM25(FakeStore):
    collection = _FakeCollection()

    def scores_for(self, embedding, ids):
        return {i: 0.7 for i in ids}


def test_hybrid_recall_pulls_in_lexically_matched_chunk():
    """向量召回只给 3 条，第 4 条靠语料级 BM25 捞进候选池。"""
    r = Retriever(store=FakeStoreWithBM25(), embedder=FakeEmbedder(), reranker=Reranker("hybrid"))
    hits = r.retrieve("exclude_unset 怎么只更新传入字段", top_k=5, rerank=True, hybrid_recall=True)
    assert "tutorial/body-updates.md" in [h.doc_id for h in hits]


def test_hybrid_recall_off_by_default_keeps_vector_pool():
    """不开混合召回时，候选池只来自向量库（第 4 条进不来）。"""
    r = Retriever(store=FakeStoreWithBM25(), embedder=FakeEmbedder(), reranker=Reranker("none"))
    hits = r.retrieve("exclude_unset 怎么只更新传入字段", top_k=5, rerank=False, hybrid_recall=False)
    assert "tutorial/body-updates.md" not in [h.doc_id for h in hits]
