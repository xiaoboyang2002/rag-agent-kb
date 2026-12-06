"""问答编排：Agent 路由 → 检索 → 构建 Prompt → 流式回答 → 写入记忆。"""
from __future__ import annotations

import json
import time
from collections.abc import Iterator
from typing import Any

from app.config import settings
from app.logging_conf import get_logger
from app.models.schemas import SourceItem
from app.services.agent import Agent
from app.services.llm import LLMClient
from app.services.memory import Memory
from app.services.retriever import Retriever
from app.services.vector_store import SearchHit

log = get_logger(__name__)

SYSTEM_PROMPT = (
    "你是技术文档知识库助手。请严格遵守：\n"
    "1. 优先且仅依据下面提供的【上下文】回答；上下文不足时明确说明“知识库中未找到”，不要编造。\n"
    "2. 回答使用简体中文，代码/命令/字段名保留原文；必要时给出简短代码示例。\n"
    "3. 引用上下文时在句末标注编号，如 [1]、[2]。\n"
    "4. 回答控制在 300 字以内（代码不计入）。"
)

NO_RAG_SYSTEM_PROMPT = (
    "你是一名熟悉 FastAPI 的工程师，请根据你自己的知识用简体中文回答，回答控制在 300 字以内。"
)


def _sse(event: str, data: Any) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


def _fmt_context(hits: list[SearchHit]) -> str:
    blocks = []
    for i, h in enumerate(hits, 1):
        blocks.append(f"[{i}] 来源: {h.doc_id} | {h.title}\n{h.text}")
    return "\n\n".join(blocks)


def _tool_context(tool_calls: list[dict]) -> str:
    lines = []
    for tc in tool_calls:
        lines.append(f"- 工具 {tc['tool']}({tc['arguments']}) 返回: {json.dumps(tc['result'], ensure_ascii=False)[:600]}")
    return "\n".join(lines)


class QAService:
    def __init__(self, retriever: Retriever | None = None, llm: LLMClient | None = None,
                 memory: Memory | None = None, agent: Agent | None = None):
        self.retriever = retriever or Retriever()
        self.llm = llm or LLMClient()
        self.memory = memory or Memory()
        self.agent = agent or Agent(store=self.retriever.store)

    # ---------- 构建消息 ----------
    def _build_messages(self, question: str, hits: list[SearchHit], mode: str,
                        tool_calls: list[dict], session_id: str) -> list[dict]:
        system = SYSTEM_PROMPT if mode == "rag" else NO_RAG_SYSTEM_PROMPT
        msgs: list[dict] = [{"role": "system", "content": system}]
        # 多轮记忆
        for h in self.memory.history(session_id):
            if h["role"] in ("user", "assistant"):
                msgs.append({"role": h["role"], "content": h["content"][:800]})
        user_parts = []
        if tool_calls:
            user_parts.append("【工具调用结果】\n" + _tool_context(tool_calls))
        if mode == "rag" and hits:
            user_parts.append("【上下文】\n" + _fmt_context(hits))
        user_parts.append(f"【问题】{question}")
        msgs.append({"role": "user", "content": "\n\n".join(user_parts)})
        return msgs

    # ---------- 流式 ----------
    def stream_answer(self, question: str, session_id: str, mode: str = "rag",
                      rerank: bool = True, use_agent: bool = False, top_k: int | None = None) -> Iterator[str]:
        """产出 SSE 文本：sources → token* → done。"""
        t0 = time.perf_counter()
        tool_calls = self.agent.run(question, session_id) if use_agent else []
        hits = self.retriever.retrieve(question, top_k=top_k, rerank=rerank) if mode == "rag" else []
        sources = [SourceItem(idx=i, source=h.doc_id, title=h.title, score=round(h.score, 4),
                              snippet=h.text[:160].replace("\n", " ")).model_dump()
                   for i, h in enumerate(hits, 1)]
        yield _sse("sources", {"sources": sources, "tool_calls": tool_calls})

        msgs = self._build_messages(question, hits, mode, tool_calls, session_id)
        answer_buf = []
        for piece in self.llm.stream(msgs):
            answer_buf.append(piece)
            yield _sse("token", {"t": piece})

        answer = "".join(answer_buf).strip()
        self.memory.append(session_id, "user", question)
        self.memory.append(session_id, "assistant", answer)
        latency = (time.perf_counter() - t0) * 1000
        yield _sse("done", {"latency_ms": round(latency), "mode": mode, "rerank": rerank,
                            "n_sources": len(sources), "tools": [t["tool"] for t in tool_calls]})

    # ---------- 非流式（评测用） ----------
    def answer(self, question: str, session_id: str = "default", mode: str = "rag",
               rerank: bool = True, use_agent: bool = False, top_k: int | None = None) -> dict:
        t0 = time.perf_counter()
        tool_calls = self.agent.run(question, session_id) if use_agent else []
        hits = self.retriever.retrieve(question, top_k=top_k, rerank=rerank) if mode == "rag" else []
        msgs = self._build_messages(question, hits, mode, tool_calls, session_id)
        resp = self.llm.chat(msgs)
        latency = (time.perf_counter() - t0) * 1000
        answer = resp["content"].strip()
        # 与流式路径一致：写入会话记忆
        self.memory.append(session_id, "user", question)
        self.memory.append(session_id, "assistant", answer)
        return {
            "answer": answer,
            "sources": [SourceItem(idx=i, source=h.doc_id, title=h.title, score=round(h.score, 4),
                                   snippet=h.text[:160].replace("\n", " ")).model_dump()
                        for i, h in enumerate(hits, 1)],
            "tool_calls": tool_calls,
            "latency_ms": round(latency),
        }
