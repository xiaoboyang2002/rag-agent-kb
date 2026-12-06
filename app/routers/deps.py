"""依赖注入：进程内单例，避免每次请求重连 Chroma / SQLite。"""
from __future__ import annotations

from functools import lru_cache

from app.services.embedder import Embedder
from app.services.ingest import IngestService
from app.services.llm import LLMClient
from app.services.memory import Memory
from app.services.qa_service import QAService
from app.services.retriever import Retriever


@lru_cache
def get_llm() -> LLMClient:
    return LLMClient()


@lru_cache
def get_embedder() -> Embedder:
    return Embedder()


@lru_cache
def get_retriever() -> Retriever:
    return Retriever(embedder=get_embedder())


@lru_cache
def get_memory() -> Memory:
    return Memory()


@lru_cache
def get_ingest() -> IngestService:
    return IngestService(store=get_retriever().store, embedder=get_embedder())


@lru_cache
def get_qa() -> QAService:
    return QAService(retriever=get_retriever(), llm=get_llm(), memory=get_memory())
