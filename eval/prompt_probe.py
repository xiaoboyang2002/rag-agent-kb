"""探针：对比“现行 prompt”与“加强拒答边界 prompt”在若干关键题上的输出。不改正式代码。"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import app.services.qa_service as qa_mod  # noqa: E402
from app.config import settings  # noqa: E402
from app.services.qa_service import QAService  # noqa: E402

settings.hybrid_recall = True

NEW_PROMPT = (
    "你是技术文档知识库助手。请严格遵守：\n"
    "1. 仅依据下面提供的【上下文】回答；上下文不足时明确说明“知识库中未找到”，不要编造。\n"
    "2. 如果上下文只是出现了与问题相关的零散词汇，但没有明确指出该功能、参数或用法，"
    "仍然要回答“知识库中未找到”，不要用通用知识补充。\n"
    "3. 回答使用简体中文，代码/命令/字段名保留原文；必要时给出简短代码示例。\n"
    "4. 引用上下文时在句末标注编号，如 [1]、[2]。\n"
    "5. 回答控制在 300 字以内（代码不计入）。"
)

PROBES = [
    (138, "FastAPI 内置的会话管理和登录认证（session middleware）怎么开启？"),
    (148, "FastAPI 内置的 OpenAPI 文档访问密码保护（docs 密码）怎么配置？"),
    (1, "FastAPI 是基于哪两个库构建的？"),
    (44, "如何基于 BaseHTTPMiddleware 编写自定义中间件？需要注意什么？"),
    (13, "如何给请求体字段增加校验，例如价格 price 必须大于 0？"),
]


def run(label: str, prompt: str) -> None:
    qa_mod.SYSTEM_PROMPT = prompt
    qa = QAService()
    print(f"\n########## {label}")
    for qid, q in PROBES:
        res = qa.answer(q, session_id=f"probe-{label}-{qid}", mode="rag", rerank=True)
        print(f"\n#{qid} {res['answer'][:260].replace(chr(10), ' ')}")


def main() -> None:
    run("现行", qa_mod.SYSTEM_PROMPT)
    run("加强", NEW_PROMPT)


if __name__ == "__main__":
    main()
