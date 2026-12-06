"""文档加载：Markdown / PDF → 纯文本，并清理 MkDocs 模板痕迹。"""
from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path

from app.logging_conf import get_logger
from app.services.chunker import clean_heading

log = get_logger(__name__)

# MkDocs / FastAPI 文档里的模板语法，解析时去掉
_MACRO_PATTERNS = [
    re.compile(r"\{/\*.*?\*/\}"),          # {/* ... */}
    re.compile(r"\{\*.*?\*\}"),            # {* ../../docs_src/... *}
    re.compile(r"<!--.*?-->", re.S),       # HTML 注释
    re.compile(r"^\s*\{/\*\s*.*?\s\*/\}\s*$", re.M),
]
SUPPORTED_SUFFIX = {".md", ".markdown", ".pdf"}


@dataclass
class LoadedDoc:
    source: str          # 相对语料根目录的路径，作为 doc_id
    title: str
    text: str
    chars: int
    sha1: str


def _clean_markdown(text: str) -> str:
    for pat in _MACRO_PATTERNS:
        text = pat.sub("", text)
    # 压缩 3 个以上空行
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _extract_title(text: str, fallback: str) -> str:
    m = re.search(r"^#\s+(.+?)\s*$", text, re.M)
    return clean_heading(m.group(1)) if m else fallback


def load_markdown(path: Path, root: Path) -> LoadedDoc:
    raw = path.read_text(encoding="utf-8", errors="ignore")
    text = _clean_markdown(raw)
    rel = path.relative_to(root).as_posix()
    return LoadedDoc(
        source=rel,
        title=_extract_title(text, path.stem),
        text=text,
        chars=len(text),
        sha1=hashlib.sha1(raw.encode("utf-8", errors="ignore")).hexdigest(),
    )


def load_pdf(path: Path, root: Path) -> LoadedDoc:
    from pypdf import PdfReader  # 延迟导入

    reader = PdfReader(str(path))
    pages = []
    for i, page in enumerate(reader.pages):
        pages.append(page.extract_text() or "")
    text = "\n\n".join(pages).strip()
    rel = path.relative_to(root).as_posix()
    return LoadedDoc(
        source=rel,
        title=_extract_title(text, path.stem),
        text=text,
        chars=len(text),
        sha1=hashlib.sha1(text.encode("utf-8", errors="ignore")).hexdigest(),
    )


def load_document(path: Path, root: Path) -> LoadedDoc | None:
    if path.suffix.lower() not in SUPPORTED_SUFFIX:
        return None
    try:
        if path.suffix.lower() == ".pdf":
            doc = load_pdf(path, root)
        else:
            doc = load_markdown(path, root)
        log.info("loaded %s (%d chars)", doc.source, doc.chars)
        return doc
    except Exception:
        log.exception("failed to load %s", path)
        return None


def iter_corpus(corpus_dir: Path) -> list[Path]:
    if not corpus_dir.exists():
        return []
    return sorted(p for p in corpus_dir.rglob("*") if p.is_file() and p.suffix.lower() in SUPPORTED_SUFFIX)
