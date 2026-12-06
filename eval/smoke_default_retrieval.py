"""冒烟：默认配置（HYBRID_RECALL=true + 精排）下，检索是否仍能命中 #12/#13 的期望文档。"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.config import settings  # noqa: E402
from app.services.retriever import Retriever  # noqa: E402

CASES = [
    ("如何用 Pydantic 模型接收 JSON 请求体？", "tutorial/body.md"),
    ("如何给请求体字段增加校验，例如价格 price 必须大于 0？", "tutorial/body-fields.md"),
    ("FastAPI() 构造函数里可以设置哪些元数据参数（title、description 等）？", "tutorial/metadata.md"),
]


def main() -> None:
    print(f"hybrid_recall={settings.hybrid_recall} rerank_mode={settings.rerank_mode}")
    r = Retriever()
    for q, expect in CASES:
        hits = r.retrieve(q, top_k=5)
        docs = [h.doc_id for h in hits]
        print(f"{'✓' if expect in docs else '✗'} 期望 {expect} -> {docs}")


if __name__ == "__main__":
    main()
