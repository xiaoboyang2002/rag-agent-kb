"""Embedding：走 Ollama /api/embed。"""
from __future__ import annotations

import math
import random
import time

import httpx

from app.config import settings
from app.logging_conf import get_logger

log = get_logger(__name__)


def _random_unit(dim: int, seed: str) -> list[float]:
    """与任何真实向量都不相关的单位向量（避免零向量导致余弦距离 NaN）。"""
    rnd = random.Random(hash(seed) & 0xFFFFFFFF)
    v = [rnd.gauss(0, 1) for _ in range(dim)]
    norm = math.sqrt(sum(x * x for x in v)) or 1.0
    return [x / norm for x in v]


class Embedder:
    """带查询向量缓存的 Embedder。

    缓存主要给评测/批量场景用：本机 6GB 显存里 qwen 与 bge-m3 不能稳定共存，
    如果每题都现场算 query 向量，Ollama 会反复卸载/重载两个模型（单题从 40s 掉到 85s）。
    先把题目向量预热进缓存，生成阶段就不会再触发 bge-m3 加载。
    """

    _CACHE_MAX = 512

    def __init__(self, model: str | None = None, base_url: str | None = None):
        self.model = model or settings.embed_model
        self.base_url = (base_url or settings.ollama_base_url).rstrip("/")
        self._cache: dict[str, list[float]] = {}

    def embed(self, texts: list[str], batch_size: int = 32, retries: int = 3) -> list[list[float]]:
        """批量向量化。Ollama 偶发 500（如 bge-m3 对个别输入返回 NaN）时：
        整批失败 → 逐条重试；单条仍失败 → 用随机单位向量占位并记录警告，保证入库不中断。"""
        vectors: list[list[float]] = []
        with httpx.Client(timeout=settings.request_timeout) as client:
            for i in range(0, len(texts), batch_size):
                batch = texts[i:i + batch_size]
                try:
                    data = self._post_embed(client, batch, retries)
                    vectors.extend(data["embeddings"])
                except RuntimeError:
                    log.warning("batch embed failed (%d items), falling back to per-item", len(batch))
                    for t in batch:
                        vectors.append(self._embed_one_safe(client, t, retries))
        return vectors

    def embed_one(self, text: str) -> list[float]:
        cached = self._cache.get(text)
        if cached is not None:
            return cached
        vec = self.embed([text])[0]
        if len(self._cache) >= self._CACHE_MAX:
            self._cache.pop(next(iter(self._cache)))
        self._cache[text] = vec
        return vec

    def prewarm(self, texts: list[str], batch_size: int = 16) -> int:
        """先把一批 query 向量算进缓存（一次批量请求），避免生成阶段反复加载 embedding 模型。
        返回新增缓存条数。"""
        todo = [t for t in dict.fromkeys(texts) if t not in self._cache]
        if not todo:
            return 0
        for start in range(0, len(todo), batch_size):
            batch = todo[start:start + batch_size]
            for t, v in zip(batch, self.embed(batch, batch_size=len(batch))):
                self._cache[t] = v
        while len(self._cache) > self._CACHE_MAX * 4:
            self._cache.pop(next(iter(self._cache)))
        return len(todo)

    # ---------- 内部 ----------
    def _embed_one_safe(self, client: httpx.Client, text: str, retries: int) -> list[float]:
        for candidate in (text, text.encode("ascii", "ignore").decode() or "empty"):
            try:
                return self._post_embed(client, [candidate], retries)["embeddings"][0]
            except RuntimeError:
                continue
        dim = self._dim_hint(client)
        log.warning("embedding failed for text, using random unit vector (dim=%s): %r", dim, text[:80])
        return _random_unit(dim, text)

    def _dim_hint(self, client: httpx.Client) -> int:
        try:
            return len(self._post_embed(client, ["dimension probe"], 1)["embeddings"][0])
        except RuntimeError:
            return 1024

    def _post_embed(self, client: httpx.Client, batch: list[str], retries: int) -> dict:
        last_exc: Exception | None = None
        for attempt in range(1, retries + 1):
            try:
                resp = client.post(f"{self.base_url}/api/embed",
                                   json={"model": self.model, "input": batch})
                resp.raise_for_status()
                return resp.json()
            except (httpx.HTTPError, KeyError, ValueError) as exc:
                last_exc = exc
                wait = 2 * attempt
                log.warning("embed attempt %d/%d failed (%s), retry in %ss", attempt, retries, exc, wait)
                time.sleep(wait)
        raise RuntimeError(f"embedding failed after {retries} attempts: {last_exc}")

    def ping(self) -> bool:
        try:
            with httpx.Client(timeout=5) as client:
                r = client.get(f"{self.base_url}/api/tags")
                return r.status_code == 200
        except Exception:
            return False
