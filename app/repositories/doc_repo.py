"""文档元数据仓储（SQLite）：documents 表 + 统计查询，供 Agent 的 query_db 工具使用。"""
from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from datetime import datetime

from app.config import settings

SCHEMA = """
CREATE TABLE IF NOT EXISTS documents (
    doc_id     TEXT PRIMARY KEY,
    title      TEXT NOT NULL,
    source     TEXT NOT NULL,
    n_chunks   INTEGER NOT NULL DEFAULT 0,
    chars      INTEGER NOT NULL DEFAULT 0,
    sha1       TEXT,
    ingested_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS sessions (
    session_id  TEXT PRIMARY KEY,
    created_at  TEXT NOT NULL,
    last_active TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS messages (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL,
    role       TEXT NOT NULL,
    content    TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_messages_session ON messages(session_id, id);
"""


class DocRepo:
    def __init__(self, path: str | None = None):
        self.path = str(path or settings.sqlite_file)

    @contextmanager
    def conn(self):
        settings.sqlite_file.parent.mkdir(parents=True, exist_ok=True)
        con = sqlite3.connect(self.path)
        con.row_factory = sqlite3.Row
        try:
            con.executescript(SCHEMA)
            yield con
            con.commit()
        finally:
            con.close()

    # ---------- documents ----------
    def upsert_document(self, doc_id: str, title: str, source: str, n_chunks: int,
                        chars: int, sha1: str) -> None:
        with self.conn() as con:
            con.execute(
                """INSERT INTO documents(doc_id,title,source,n_chunks,chars,sha1,ingested_at)
                   VALUES(?,?,?,?,?,?,?)
                   ON CONFLICT(doc_id) DO UPDATE SET title=excluded.title, source=excluded.source,
                     n_chunks=excluded.n_chunks, chars=excluded.chars, sha1=excluded.sha1,
                     ingested_at=excluded.ingested_at""",
                (doc_id, title, source, n_chunks, chars, sha1, datetime.now().isoformat(timespec="seconds")),
            )

    def delete_document(self, doc_id: str) -> None:
        with self.conn() as con:
            con.execute("DELETE FROM documents WHERE doc_id=?", (doc_id,))

    def reset(self) -> None:
        """清空文档元数据（与向量库 --reset 同步）。"""
        with self.conn() as con:
            con.execute("DELETE FROM documents")

    def list_documents(self) -> list[dict]:
        with self.conn() as con:
            rows = con.execute("SELECT * FROM documents ORDER BY source").fetchall()
            return [dict(r) for r in rows]

    def stats(self) -> dict:
        with self.conn() as con:
            r = con.execute(
                "SELECT COUNT(*) AS documents, COALESCE(SUM(n_chunks),0) AS chunks, "
                "COALESCE(SUM(chars),0) AS total_chars FROM documents"
            ).fetchone()
            return dict(r)
