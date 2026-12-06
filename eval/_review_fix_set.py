"""人工复核后的评测集修订（仅标签/关键词，不改题目本身）：
- #54 / #76 / #80 / #83：答案语义正确但关键词过硬 → 放宽关键词
- #150：Trio 其实写在 async.md（基于 AnyIO，兼容 asyncio 与 Trio）→ 从 C 层移到 B 层
"""
import json
from pathlib import Path

P = Path(__file__).resolve().parent / "eval_set.jsonl"
rows = [json.loads(l) for l in P.read_text(encoding="utf-8").splitlines() if l.strip()]
by_id = {r["id"]: r for r in rows}

by_id[54]["keywords"] = [["strict_content_type"], ["CSRF", "csrf", "安全", "攻击", "预检"]]
by_id[76]["keywords"] = [["callbacks"], ["APIRoute", "APIRouter", "callback_url"]]
by_id[80]["keywords"] = [["PyJWT", "pyjwt"]]
by_id[83]["keywords"] = [["openapi_tags", "tags"], ["name", "名称"]]

r = by_id[150]
r.update(layer="B_version", judge="keywords", expect="async.md",
         keywords=[["Trio"], ["AnyIO", "anyio"]])

P.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
from collections import Counter
print(Counter(r["layer"] for r in rows))
