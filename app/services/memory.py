"""会话记忆（SQLite，替代 Redis）：多轮历史写入 / 读取 / 关键词回忆。"""
from __future__ import annotations

import sqlite3
from datetime import datetime

from app.config import settings
from app.logging_conf import get_logger

log = get_logger(__name__)


class Memory:
    def __init__(self, path: str | None = None):
        self.path = str(path or settings.sqlite_file)
        settings.sqlite_file.parent.mkdir(parents=True, exist_ok=True)
        with self._conn() as con:
            con.executescript("""
                CREATE TABLE IF NOT EXISTS sessions (
                    session_id TEXT PRIMARY KEY, created_at TEXT NOT NULL, last_active TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT, session_id TEXT NOT NULL,
                    role TEXT NOT NULL, content TEXT NOT NULL, created_at TEXT NOT NULL);
                CREATE INDEX IF NOT EXISTS idx_msg_session ON messages(session_id, id);
            """)

    def _conn(self) -> sqlite3.Connection:
        con = sqlite3.connect(self.path)
        con.row_factory = sqlite3.Row
        return con

    def append(self, session_id: str, role: str, content: str) -> None:
        now = datetime.now().isoformat(timespec="seconds")
        with self._conn() as con:
            con.execute(
                "INSERT INTO sessions(session_id,created_at,last_active) VALUES(?,?,?) "
                "ON CONFLICT(session_id) DO UPDATE SET last_active=excluded.last_active",
                (session_id, now, now),
            )
            con.execute("INSERT INTO messages(session_id,role,content,created_at) VALUES(?,?,?,?)",
                        (session_id, role, content, now))

    def history(self, session_id: str, max_turns: int | None = None) -> list[dict]:
        turns = max_turns or settings.max_history_turns
        with self._conn() as con:
            rows = con.execute(
                "SELECT role, content FROM messages WHERE session_id=? ORDER BY id DESC LIMIT ?",
                (session_id, turns * 2),
            ).fetchall()
        return [{"role": r["role"], "content": r["content"]} for r in reversed(rows)]

    def recall(self, session_id: str, keyword: str, limit: int = 5) -> list[dict]:
        """按关键词回忆历史对话（Agent 的 memory 工具）。
        关键词为空或没有命中时，退化为返回最近的几条消息，保证工具总有可用结果。"""
        kw = (keyword or "").strip()
        with self._conn() as con:
            if kw:
                rows = con.execute(
                    "SELECT role, content, created_at FROM messages "
                    "WHERE session_id=? AND content LIKE ? ORDER BY id DESC LIMIT ?",
                    (session_id, f"%{kw}%", limit),
                ).fetchall()
            else:
                rows = []
            if not rows:
                rows = con.execute(
                    "SELECT role, content, created_at FROM messages "
                    "WHERE session_id=? ORDER BY id DESC LIMIT ?", (session_id, limit),
                ).fetchall()
        return [dict(r) for r in rows]

    def list_sessions(self, limit: int = 50) -> list[dict]:
        with self._conn() as con:
            rows = con.execute(
                """SELECT s.session_id, s.last_active,
                          (SELECT COUNT(*) FROM messages m WHERE m.session_id=s.session_id) AS n_messages
                   FROM sessions s ORDER BY s.last_active DESC LIMIT ?""", (limit,)
            ).fetchall()
        return [dict(r) for r in rows]
