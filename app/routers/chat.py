"""问答接口：/chat (SSE 流式) 与 /chat/answer (JSON，评测用)。"""
from __future__ import annotations

from fastapi import APIRouter
from fastapi.responses import StreamingResponse

from app.models.schemas import ChatAnswer, ChatRequest
from app.routers import deps

router = APIRouter(tags=["chat"])


@router.post("/chat")
def chat(req: ChatRequest):
    qa = deps.get_qa()
    gen = qa.stream_answer(req.question, req.session_id, mode=req.mode, rerank=req.rerank,
                           use_agent=req.use_agent, top_k=req.top_k)
    return StreamingResponse(gen, media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@router.post("/chat/answer", response_model=ChatAnswer)
def chat_answer(req: ChatRequest):
    qa = deps.get_qa()
    res = qa.answer(req.question, req.session_id, mode=req.mode, rerank=req.rerank,
                    use_agent=req.use_agent, top_k=req.top_k)
    return ChatAnswer(question=req.question, answer=res["answer"], mode=req.mode,
                      rerank=req.rerank, sources=res["sources"], tool_calls=res["tool_calls"],
                      latency_ms=res["latency_ms"])
