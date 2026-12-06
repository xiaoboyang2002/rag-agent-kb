"""切词（词面通路共用）：英文/数字按词，中文按单字 + 相邻双字。

从 reranker.py 抽出来，供精排（候选内 IDF-BM25）和语料级 BM25 召回共用同一套切分，
避免两处口径不一致导致「召回捞到了、精排又判成不相关」。
"""
from __future__ import annotations

import re

TOKEN = re.compile(r"[A-Za-z0-9_]+|[\u4e00-\u9fa5]+")

STOPWORDS = {
    "的", "了", "是", "在", "和", "与", "或", "及", "等", "怎么", "如何", "什么", "哪些", "哪个", "可以",
    "需要", "应该", "进行", "实现", "使用", "一个", "这个", "那个", "以及", "或者", "时候", "之后", "之前",
    "必须", "不要", "不会", "就是", "还有", "如果", "因为", "所以", "但是", "并", "把", "被", "给", "对",
    "从", "到", "用", "为", "以", "于", "吗", "呢", "我", "你", "他", "它", "我们", "你们", "这", "那",
    "些", "个", "多少", "the", "a", "an", "of", "to", "in", "on", "for", "and", "or", "how", "what", "which",
    "is", "are", "with", "by", "from", "as", "at", "it", "be", "do", "can", "should", "when", "why",
}


def tokenize(s: str, query_side: bool = False) -> list[str]:
    """英文/数字按词；中文按 单字 + 相邻双字。query_side=True 时去虚词与单字中文。"""
    words = TOKEN.findall(s)
    out: list[str] = []
    for raw in words:
        if raw[0].isascii():
            t = raw.lower()
            if query_side and t in STOPWORDS:
                continue
            out.append(t)
        else:
            chars = list(raw)
            if not query_side:
                out.extend(chars)
            elif len(chars) > 1:
                out.extend(chars)  # 查询侧单字信息量太低，下面统一过滤
            for a, b in zip(chars, chars[1:]):
                out.append(a + b)
    if query_side:
        out = [t for t in out if t not in STOPWORDS and not (len(t) == 1 and not t.isascii())]
    return out
