"""Agent 工具层：用 Ollama Tool Calling 让模型决定是否调用
  1) query_db   查询知识库元数据（文档数 / 切片数 / 某文档的切片列表）
  2) call_api   调用 HTTP 接口（本服务 /health、/documents/stats，或外部 GET）
  3) memory     回忆当前会话里与关键词相关的历史消息
"""
from __future__ import annotations

import json
from typing import Any

import httpx

from app.config import settings
from app.logging_conf import get_logger
from app.repositories.doc_repo import DocRepo
from app.services.llm import LLMClient
from app.services.memory import Memory
from app.services.vector_store import VectorStore

log = get_logger(__name__)

TOOLS_SCHEMA: list[dict] = [
    {
        "type": "function",
        "function": {
            "name": "query_db",
            "description": "查询知识库元数据：文档数量、切片数量、某文档包含哪些切片。当用户询问知识库规模/内容构成时调用。",
            "parameters": {
                "type": "object",
                "properties": {
                    "metric": {
                        "type": "string",
                        "enum": ["stats", "list_documents", "chunks_of_doc"],
                        "description": "stats=总体统计；list_documents=列出全部文档；chunks_of_doc=某文档的切片",
                    },
                    "doc_id": {"type": "string", "description": "chunks_of_doc 时必填，文档相对路径"},
                },
                "required": ["metric"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "call_api",
            "description": "调用一个 HTTP 接口并返回结果。health=检查服务健康；stats=知识库统计接口；external=外部 GET 请求(url 必填)。",
            "parameters": {
                "type": "object",
                "properties": {
                    "endpoint": {"type": "string", "enum": ["health", "stats", "external"]},
                    "url": {"type": "string", "description": "endpoint=external 时必填"},
                },
                "required": ["endpoint"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "memory",
            "description": "在当前会话的历史对话中按关键词回忆之前聊过的内容；关键词留空则返回最近几条对话。用户提到“刚才/之前/上面说过/我问了什么”时调用。",
            "parameters": {
                "type": "object",
                "properties": {"keyword": {"type": "string", "description": "要回忆的内容关键词（如“文档”“参数”）；泛指词如“问题”不如留空"}},
                "required": ["keyword"],
            },
        },
    },
]

AGENT_SYSTEM_PROMPT = (
    "你是知识库助手的路由层。请判断用户问题是否需要调用工具：\n"
    "- 询问知识库有多少文档/切片、包含哪些文档 → query_db\n"
    "- 需要检查服务状态或调用外部接口 → call_api\n"
    "- 提到之前聊过的内容 → memory\n"
    "- 其他普通知识问题不需要调用工具，直接回答即可（简短说明你会去查知识库）。"
)


class Agent:
    def __init__(self, llm: LLMClient | None = None, repo: DocRepo | None = None,
                 memory: Memory | None = None, store: VectorStore | None = None,
                 api_base: str = "http://127.0.0.1:8000"):
        self.llm = llm or LLMClient()
        self.repo = repo or DocRepo()
        self.memory = memory or Memory()
        self.store = store
        self.api_base = api_base.rstrip("/")

    # ---------- 对外 ----------
    def run(self, question: str, session_id: str) -> list[dict]:
        """返回 tool_calls 记录列表；无工具调用则返回 []。"""
        messages = [
            {"role": "system", "content": AGENT_SYSTEM_PROMPT},
            {"role": "user", "content": question},
        ]
        try:
            resp = self.llm.chat(messages, tools=TOOLS_SCHEMA, max_tokens=256)
        except Exception:
            log.exception("agent planning failed")
            return []
        calls = resp.get("tool_calls") or []
        results = []
        for c in calls:
            fn = c.get("function") or {}
            name = fn.get("name")
            args = fn.get("arguments") or {}
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except json.JSONDecodeError:
                    args = {}
            try:
                output = self.execute(name, args, session_id)
            except Exception as exc:  # noqa: BLE001
                output = {"error": str(exc)}
            results.append({"tool": name, "arguments": args, "result": output})
            log.info("tool %s(%s) -> %s", name, args, str(output)[:120])
        return results

    def execute(self, name: str, args: dict, session_id: str) -> dict:
        if name == "query_db":
            return self._query_db(args)
        if name == "call_api":
            return self._call_api(args)
        if name == "memory":
            return self._memory(args, session_id)
        return {"error": f"unknown tool {name}"}

    # ---------- tools ----------
    def _query_db(self, args: dict) -> dict[str, Any]:
        metric = args.get("metric", "stats")
        if metric == "stats":
            return self.repo.stats()
        if metric == "list_documents":
            docs = self.repo.list_documents()
            return {"count": len(docs), "documents": [
                {"doc_id": d["doc_id"], "title": d["title"], "n_chunks": d["n_chunks"]} for d in docs[:30]]}
        if metric == "chunks_of_doc":
            doc_id = args.get("doc_id")
            if not self.store or not doc_id:
                return {"error": "doc_id required"}
            res = self.store.collection.get(where={"doc_id": doc_id}, limit=10)
            return {"doc_id": doc_id, "n": len(res.get("ids", [])),
                    "titles": (res.get("metadatas") or [{}])[0].get("title") if res.get("metadatas") else None}
        return {"error": f"unknown metric {metric}"}

    def _call_api(self, args: dict) -> dict[str, Any]:
        endpoint = args.get("endpoint", "health")
        if endpoint == "health":
            url = f"{self.api_base}/health"
        elif endpoint == "stats":
            url = f"{self.api_base}/documents/stats"
        else:
            url = args.get("url")
            if not url:
                return {"error": "url required"}
        try:
            r = httpx.get(url, timeout=8)
            try:
                body = r.json()
            except ValueError:
                body = r.text[:500]
            return {"url": url, "status_code": r.status_code, "body": body}
        except Exception as exc:  # noqa: BLE001
            return {"url": url, "error": str(exc)}

    def _memory(self, args: dict, session_id: str) -> dict[str, Any]:
        kw = args.get("keyword", "")
        hits = self.memory.recall(session_id, kw, limit=5)
        return {"keyword": kw, "n": len(hits), "messages": hits}
