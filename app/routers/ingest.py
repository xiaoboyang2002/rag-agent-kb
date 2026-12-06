"""文档入库 / 列表 / 删除 / 会话历史。"""
from __future__ import annotations

from fastapi import APIRouter, HTTPException, Query

from app.models.schemas import DocumentOut, IngestRequest, IngestResponse, SessionOut
from app.repositories.doc_repo import DocRepo
from app.routers import deps

router = APIRouter(tags=["documents"])


@router.post("/ingest", response_model=IngestResponse)
def ingest(req: IngestRequest):
    res = deps.get_ingest().ingest_paths(req.paths, reset=req.reset)
    return IngestResponse(**res)


@router.get("/documents", response_model=list[DocumentOut])
def list_documents():
    return [DocumentOut(**d) for d in DocRepo().list_documents()]


@router.delete("/documents/{doc_id:path}", response_model=dict)
def delete_document(doc_id: str):
    deps.get_retriever().store.delete_doc(doc_id)
    DocRepo().delete_document(doc_id)
    return {"deleted": doc_id}


@router.get("/sessions", response_model=list[SessionOut])
def list_sessions(limit: int = Query(20, le=200)):
    return [SessionOut(**s) for s in deps.get_memory().list_sessions(limit)]


@router.get("/sessions/{session_id}/messages")
def session_messages(session_id: str):
    msgs = deps.get_memory().history(session_id, max_turns=50)
    if not msgs:
        raise HTTPException(404, "session not found or empty")
    return {"session_id": session_id, "messages": msgs}
