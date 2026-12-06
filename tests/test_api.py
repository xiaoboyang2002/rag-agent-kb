"""API 单测：用 FastAPI TestClient + monkeypatch 替换 LLM/检索，不依赖 Ollama。"""
import json

import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.routers import deps
from app.services.qa_service import QAService
from app.services.vector_store import SearchHit

client = TestClient(app)


class FakeRetriever:
    class store:  # noqa: N801
        @staticmethod
        def count():
            return 1

    def retrieve(self, query, top_k=None, rerank=True, doc_id=None):
        return [SearchHit("t::0", "tutorial/index.md", "FastAPI 教程", "FastAPI 基于 Starlette 和 Pydantic [1]", 0.9)]


class FakeLLM:
    def stream(self, messages, max_tokens=None):
        yield "FastAPI 是一个现代的 "
        yield "Python Web 框架 [1]。"

    def chat(self, messages, tools=None, max_tokens=None):
        return {"content": "FastAPI 是一个现代的 Python Web 框架 [1]。", "tool_calls": []}


class FakeAgent:
    def run(self, question, session_id):
        return [{"tool": "query_db", "arguments": {"metric": "stats"}, "result": {"documents": 1}}]


class FakeMemory:
    def history(self, session_id, max_turns=None):
        return []

    def append(self, *a, **k):
        pass

    def recall(self, *a, **k):
        return []

    def list_sessions(self, *a, **k):
        return []


class FakeQA(QAService):
    """跳过父类 __init__，避免触碰 Chroma / SQLite / Ollama。"""

    def __init__(self):  # noqa: D107
        self.retriever = FakeRetriever()
        self.llm = FakeLLM()
        self.memory = FakeMemory()
        self.agent = FakeAgent()


@pytest.fixture
def fake_qa(monkeypatch):
    monkeypatch.setattr(deps, "get_qa", lambda: FakeQA())
    yield


def test_health(monkeypatch):
    monkeypatch.setattr(deps, "get_retriever", lambda: FakeRetriever())
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_chat_answer_json(fake_qa):
    r = client.post("/chat/answer", json={"question": "FastAPI 是什么？", "mode": "rag"})
    assert r.status_code == 200
    body = r.json()
    assert "FastAPI" in body["answer"]
    assert body["sources"][0]["source"] == "tutorial/index.md"
    assert body["latency_ms"] >= 0


def test_chat_sse_events_in_order(fake_qa):
    with client.stream("POST", "/chat", json={"question": "FastAPI 是什么？", "use_agent": True}) as r:
        assert r.status_code == 200
        assert r.headers["content-type"].startswith("text/event-stream")
        raw = "".join(r.iter_text())
    events = [line.split(":", 1)[1].strip() for line in raw.splitlines() if line.startswith("event:")]
    assert events[0] == "sources"
    assert events[-1] == "done"
    assert "token" in events
    done = json.loads([l for l in raw.splitlines() if l.startswith("data:")][-1][5:])
    assert done["tools"] == ["query_db"]
    tokens = "".join(json.loads(l[5:])["t"] for l in raw.splitlines()
                     if l.startswith("data:") and '"t"' in l)
    assert "Web 框架" in tokens


def test_validation_error():
    r = client.post("/chat/answer", json={"question": ""})
    assert r.status_code == 422
