"""从 GitHub 拉取 FastAPI 官方英文文档（Markdown）到 data/corpus。

用法：python scripts/fetch_corpus.py
只下载 docs/en/docs 下的 .md，排除自动生成/与问答无关的文件。
"""
from __future__ import annotations

import sys
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from app.config import settings  # noqa: E402

API = "https://api.github.com/repos/fastapi/fastapi/contents/docs/en/docs"
# 下载源：jsDelivr CDN 国内可达，raw.githubusercontent 作为备选
RAWS = [
    "https://cdn.jsdelivr.net/gh/fastapi/fastapi@master/docs/en/docs",
    "https://raw.githubusercontent.com/fastapi/fastapi/master/docs/en/docs",
]
SKIP_DIRS = {"img", "css", "js", "reference", "about", "resources"}
SKIP_FILES = {"release-notes.md", "fastapi-people.md", "contributing.md", "help-fastapi.md",
              "newsletter.md", "agent-banner.md", "translation-banner.md", "_llm-test.md",
              "external-links.md", "management.md"}
HEADERS = {"User-Agent": "rag-kb-fetch"}


def list_dir(path: str, client: httpx.Client) -> list[dict]:
    r = client.get(f"{API}/{path}" if path else API, headers=HEADERS, timeout=30)
    r.raise_for_status()
    return r.json()


def walk(path: str, client: httpx.Client, out: list[str]) -> None:
    for item in list_dir(path, client):
        name = item["name"]
        if item["type"] == "dir":
            if name in SKIP_DIRS:
                continue
            walk(f"{path}/{name}" if path else name, client, out)
        elif name.endswith(".md") and name not in SKIP_FILES:
            out.append(f"{path}/{name}" if path else name)


def fetch_text(rel: str, client: httpx.Client) -> str | None:
    for base in RAWS:
        for attempt in range(2):
            try:
                r = client.get(f"{base}/{rel}", headers=HEADERS, timeout=20)
                if r.status_code == 200:
                    return r.text
            except httpx.HTTPError:
                continue
    return None


def main() -> None:
    corpus = settings.corpus_path
    corpus.mkdir(parents=True, exist_ok=True)
    files: list[str] = []
    with httpx.Client(follow_redirects=True) as client:
        walk("", client, files)
        print(f"found {len(files)} markdown files")
        ok = skipped = failed = 0
        for rel in files:
            dest = corpus / rel
            if dest.exists() and dest.stat().st_size > 200:
                skipped += 1
                continue
            text = fetch_text(rel, client)
            if text is None:
                print("FAILED", rel)
                failed += 1
                continue
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text(text, encoding="utf-8")
            ok += 1
    print(f"downloaded {ok}, cached {skipped}, failed {failed} -> {corpus}")


if __name__ == "__main__":
    main()
