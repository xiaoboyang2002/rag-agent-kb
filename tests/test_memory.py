"""会话记忆：写入 / 历史 / 关键词回忆（含无命中时回退到最近消息）。"""
from app.services.memory import Memory


def _mem(tmp_path):
    return Memory(path=str(tmp_path / "mem.sqlite3"))


def test_append_and_history_order(tmp_path):
    m = _mem(tmp_path)
    m.append("s", "user", "q1")
    m.append("s", "assistant", "a1")
    m.append("s", "user", "q2")
    assert [h["content"] for h in m.history("s")] == ["q1", "a1", "q2"]


def test_history_respects_max_turns(tmp_path):
    m = _mem(tmp_path)
    for i in range(10):
        m.append("s", "user", f"q{i}")
    assert len(m.history("s", max_turns=2)) == 4  # 2 轮 = 4 条消息


def test_recall_by_keyword(tmp_path):
    m = _mem(tmp_path)
    m.append("s", "user", "如何声明查询参数？")
    m.append("s", "assistant", "使用 Query 函数")
    hits = m.recall("s", "查询参数")
    assert len(hits) == 1 and hits[0]["content"].startswith("如何声明")


def test_recall_falls_back_to_recent_when_no_hit(tmp_path):
    m = _mem(tmp_path)
    m.append("s", "user", "知识库里有多少文档？")
    m.append("s", "assistant", "123 个")
    hits = m.recall("s", "毫不相关的词")
    assert len(hits) == 2  # 没命中 → 返回最近消息而不是空
    hits_empty = m.recall("s", "")
    assert len(hits_empty) == 2


def test_sessions_isolated(tmp_path):
    m = _mem(tmp_path)
    m.append("a", "user", "hello")
    assert m.history("b") == []
    assert [s["session_id"] for s in m.list_sessions()] == ["a"]
