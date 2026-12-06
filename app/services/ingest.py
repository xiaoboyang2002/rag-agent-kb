"""入库流水线：加载 → 切片 → 向量化 → 写向量库 + 元数据。"""
from __future__ import annotations

import time

from app.config import settings
from app.logging_conf import get_logger
from app.repositories.doc_repo import DocRepo
from app.services.chunker import chunk_text
from app.services.embedder import Embedder
from app.services.loader import iter_corpus, load_document
from app.services.vector_store import VectorStore

log = get_logger(__name__)


class IngestService:
    def __init__(self, store: VectorStore | None = None, embedder: Embedder | None = None,
                 repo: DocRepo | None = None):
        self.store = store or VectorStore()
        self.embedder = embedder or Embedder()
        self.repo = repo or DocRepo()

    def ingest_paths(self, paths: list[str] | None = None, reset: bool = False) -> dict:
        t0 = time.perf_counter()
        if reset:
            self.store.reset()
            self.repo.reset()
        root = settings.corpus_path
        files = [root / p for p in paths] if paths else iter_corpus(root)
        # 展开目录
        expanded = []
        for p in files:
            if p.is_dir():
                expanded.extend(iter_corpus(p))
            elif p.is_file():
                expanded.append(p)
        files = expanded

        n_docs = n_chunks = 0
        docs_out = []
        for path in files:
            doc = load_document(path, root if root in path.parents or path == root else path.parent)
            if not doc or not doc.text:
                continue
            try:
                rel = path.relative_to(root).as_posix()
            except ValueError:
                rel = path.as_posix()
            doc.source = rel
            # 重建前先删旧切片
            self.store.delete_doc(rel)
            chunks = chunk_text(rel, doc.title, doc.text)
            if not chunks:
                continue
            ids = [f"{rel}::{c.ordinal}" for c in chunks]
            texts = [f"{c.title}\n{c.text}" for c in chunks]
            metas = [{"doc_id": rel, "title": c.title, "ordinal": c.ordinal} for c in chunks]
            vectors = self.embedder.embed(texts)
            self.store.add(ids, vectors, texts, metas)
            self.repo.upsert_document(rel, doc.title, rel, len(chunks), doc.chars, doc.sha1)
            n_docs += 1
            n_chunks += len(chunks)
            docs_out.append({"doc_id": rel, "title": doc.title, "source": rel,
                             "n_chunks": len(chunks), "chars": doc.chars,
                             "ingested_at": time.strftime("%Y-%m-%dT%H:%M:%S")})
            log.info("ingested %s: %d chunks", rel, len(chunks))
        return {"documents": n_docs, "chunks": n_chunks,
                "seconds": round(time.perf_counter() - t0, 1), "docs": docs_out}
