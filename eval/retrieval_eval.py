"""只评检索链路（不调用 LLM）：对比 向量召回 vs 向量召回+hybrid 精排 的 Hit@K / MRR。

用法：python eval/retrieval_eval.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.services.retriever import Retriever  # noqa: E402


def load_set(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def rr(sources: list[str], expect: str) -> float:
    for i, s in enumerate(sources, 1):
        if expect in s:
            return 1 / i
    return 0.0


def main() -> None:
    items = [it for it in load_set(ROOT / "eval" / "eval_set.jsonl") if it.get("expect")]
    if "--layer" in sys.argv:
        keep = sys.argv[sys.argv.index("--layer") + 1].split(",")
        items = [it for it in items if it.get("layer", "A_routine") in keep]
    r = Retriever()
    stats = {"recall": {"hit1": 0, "hit3": 0, "hit5": 0, "mrr": 0.0},
             "rerank": {"hit1": 0, "hit3": 0, "hit5": 0, "mrr": 0.0}}
    changed = []
    for it in items:
        for key, rerank in (("recall", False), ("rerank", True)):
            hits = r.retrieve(it["q"], rerank=rerank)
            srcs = [h.doc_id for h in hits]
            for k, name in ((1, "hit1"), (3, "hit3"), (5, "hit5")):
                stats[key][name] += int(any(it["expect"] in s for s in srcs[:k]))
            stats[key]["mrr"] += rr(srcs, it["expect"])
        a = [h.doc_id for h in r.retrieve(it["q"], rerank=False)][:5]
        b = [h.doc_id for h in r.retrieve(it["q"], rerank=True)][:5]
        hit_a, hit_b = any(it["expect"] in s for s in a), any(it["expect"] in s for s in b)
        if hit_a != hit_b:
            changed.append((it["id"], "召回✓→精排✗" if hit_a else "召回✗→精排✓"))

    n = len(items)
    print(f"{'模式':<8}{'Hit@1':>8}{'Hit@3':>8}{'Hit@5':>8}{'MRR':>8}")
    for key, label in (("recall", "仅召回"), ("rerank", "召回+精排")):
        s = stats[key]
        print(f"{label:<8}{s['hit1']/n:>8.1%}{s['hit3']/n:>8.1%}{s['hit5']/n:>8.1%}{s['mrr']/n:>8.3f}")
    print("\n精排改变了命中结果的题：")
    for qid, ch in changed:
        print(f"  #{qid:>2} {ch}")
    if "--verbose" in sys.argv:
        print("\n精排后 top-5 未命中的题（期望文档 → 实际 top-3）：")
        for it in items:
            hits = r.retrieve(it["q"], rerank=True)
            srcs = [h.doc_id for h in hits]
            if not any(it["expect"] in s for s in srcs):
                print(f"  #{it['id']:>2} 期望 {it['expect']} | 实际 {srcs[:3]}")


if __name__ == "__main__":
    main()
