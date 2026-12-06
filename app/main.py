"""FastAPI 入口：uvicorn app.main:app --reload"""
from __future__ import annotations

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.config import settings
from app.logging_conf import setup_logging
from app.routers import chat, health, ingest

setup_logging()


def create_app() -> FastAPI:
    app = FastAPI(
        title="RAG + Agent 知识库问答系统",
        version="0.1.0",
        description=(
            "本地离线 RAG：FastAPI 文档 → 切片 → bge-m3 向量化 → ChromaDB 召回 → 精排 → "
            "Qwen 流式回答（带引用）；支持 Tool Calling（查库 / 调接口 / 会话记忆）。"
        ),
    )
    app.add_middleware(
        CORSMiddleware, allow_origins=settings.cors_origin_list,
        allow_methods=["*"], allow_headers=["*"],
    )
    app.include_router(health.router)
    app.include_router(ingest.router)
    app.include_router(chat.router)
    return app


app = create_app()
