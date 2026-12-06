"""健康检查 & 统计。"""
from __future__ import annotations

from fastapi import APIRouter

from app.config import settings
from app.models.schemas import StatsOut
from app.repositories.doc_repo import DocRepo
from app.routers import deps
from app.services.llm import LLMClient

router = APIRouter(tags=["system"])


@router.get("/health")
def health():
    store = deps.get_retriever().store
    return {
        "status": "ok",
        "ollama": LLMClient().ping(),
        "llm_model": settings.llm_model,
        "embed_model": settings.embed_model,
        "chunks_in_store": store.count(),
    }


@router.get("/documents/stats", response_model=StatsOut)
def stats():
    store = deps.get_retriever().store
    s = DocRepo().stats()
    return StatsOut(documents=s["documents"], chunks=store.count(), total_chars=s["total_chars"],
                    ollama_ok=deps.get_embedder().ping(), embed_model=settings.embed_model,
                    llm_model=settings.llm_model)
