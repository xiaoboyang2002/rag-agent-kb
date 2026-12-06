"""全局配置：所有可变参数从 .env / 环境变量读取。"""
from __future__ import annotations

import json
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[1]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env", env_file_encoding="utf-8", extra="ignore"
    )

    # Ollama / LLM
    ollama_base_url: str = "http://localhost:11434"
    llm_model: str = "qwen3.5:9b"
    embed_model: str = "bge-m3"
    llm_think: bool = False
    llm_temperature: float = 0.2
    llm_max_tokens: int = 768

    # 检索
    chunk_size: int = 900
    chunk_overlap: int = 120
    top_k: int = 5
    recall_k: int = 20
    rerank_mode: str = "hybrid"  # hybrid | crossencoder | none
    query_expansion: bool = True  # 中文问题追加英文领域词，提升跨语言召回
    hybrid_recall: bool = False   # 向量召回 ∪ 语料级 BM25 召回（RRF 融合），扩候选池后再精排
    rrf_k: int = 60               # RRF 平滑常数

    # 路径
    corpus_dir: str = "data/corpus"
    chroma_dir: str = "data/chroma"
    sqlite_path: str = "data/kb.sqlite3"
    log_dir: str = "data/logs"

    # 其他
    log_level: str = "INFO"
    max_history_turns: int = 6
    cors_origins: str = '["http://localhost:5173","http://127.0.0.1:5173"]'
    request_timeout: float = 180.0

    @property
    def corpus_path(self) -> Path:
        return PROJECT_ROOT / self.corpus_dir

    @property
    def chroma_path(self) -> Path:
        return PROJECT_ROOT / self.chroma_dir

    @property
    def sqlite_file(self) -> Path:
        return PROJECT_ROOT / self.sqlite_path

    @property
    def log_path(self) -> Path:
        return PROJECT_ROOT / self.log_dir

    @property
    def cors_origin_list(self) -> list[str]:
        try:
            return list(json.loads(self.cors_origins))
        except Exception:
            return ["*"]


settings = Settings()
