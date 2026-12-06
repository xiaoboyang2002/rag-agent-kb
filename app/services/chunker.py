"""语义切片：按 Markdown 标题分层，再按段落打包到目标长度，带重叠。"""
from __future__ import annotations

import re
from dataclasses import dataclass

from app.config import settings

_HEADING = re.compile(r"^(#{1,6})\s+(.+?)\s*$", re.M)
# 去掉 MkDocs 风格的标题锚点 / 属性，如 "WebSockets { #websockets }"
_ANCHOR = re.compile(r"\s*\{\s*[#.]?[^}]*\}\s*$")


def clean_heading(title: str) -> str:
    return _ANCHOR.sub("", title).strip()


@dataclass
class Chunk:
    doc_id: str
    title: str        # 所属标题路径，如 "Tutorial > Path Parameters"
    ordinal: int      # 文档内序号
    text: str


def _split_sections(text: str, doc_title: str) -> list[tuple[str, str]]:
    """按标题切 section，返回 (标题路径, 正文)。"""
    matches = list(_HEADING.finditer(text))
    sections: list[tuple[str, str]] = []
    if not matches:
        return [(doc_title, text)] if text.strip() else []

    # 第一个标题之前的前言
    preface = text[: matches[0].start()].strip()
    if preface:
        sections.append((doc_title, preface))

    stack: list[tuple[int, str]] = []
    for i, m in enumerate(matches):
        level = len(m.group(1))
        title = clean_heading(m.group(2))
        # 维护标题栈
        while stack and stack[-1][0] >= level:
            stack.pop()
        stack.append((level, title))
        body = text[m.end(): matches[i + 1].start() if i + 1 < len(matches) else len(text)].strip()
        parts: list[str] = []
        for t in [doc_title] + [t for _, t in stack]:
            if t and (not parts or parts[-1] != t):  # 去掉与文档标题重复的层级
                parts.append(t)
        path = " > ".join(parts)
        if body:
            sections.append((path, body))
    return sections


def _split_paragraphs(body: str) -> list[str]:
    # 代码块不拆
    parts = re.split(r"(```.*?```)", body, flags=re.S)
    paras: list[str] = []
    for p in parts:
        if p.startswith("```"):
            paras.append(p.strip("\n"))
        else:
            paras.extend(x.strip() for x in re.split(r"\n\s*\n", p) if x.strip())
    return paras


def _pack(paras: list[str], size: int, overlap: int) -> list[str]:
    """把段落打包到 ~size 字，块之间带 overlap 字的尾部重叠。"""
    chunks: list[str] = []
    buf = ""
    for p in paras:
        if len(p) > size:
            # 超长段落（大代码块）单独按句子/行硬切
            if buf:
                chunks.append(buf)
                buf = ""
            for i in range(0, len(p), size - overlap):
                chunks.append(p[i:i + size])
            continue
        if len(buf) + len(p) + 2 > size and buf:
            chunks.append(buf)
            tail = buf[-overlap:] if overlap > 0 else ""
            buf = (tail + "\n\n" + p).strip() if tail else p
        else:
            buf = (buf + "\n\n" + p).strip() if buf else p
    if buf:
        chunks.append(buf)
    return chunks


def chunk_text(doc_id: str, doc_title: str, text: str,
               size: int | None = None, overlap: int | None = None) -> list[Chunk]:
    size = size or settings.chunk_size
    overlap = settings.chunk_overlap if overlap is None else overlap
    out: list[Chunk] = []
    ordinal = 0
    for title, body in _split_sections(text, doc_title):
        for piece in _pack(_split_paragraphs(body), size, overlap):
            out.append(Chunk(doc_id=doc_id, title=title, ordinal=ordinal, text=piece))
            ordinal += 1
    return out
