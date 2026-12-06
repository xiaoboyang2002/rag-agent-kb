"""检索层 A/B：4 种配置在同一批 query embedding 上对比（不调 LLM，约几分钟）。

    1. 向量召回                 (hybrid_recall=False, rerank=False)
    2. 向量召回 + 精排           (False, True)   ← 上一轮 150 题用的两种模式
    3. 混合召回                 (True,  False)
    4. 混合召回 + 精排           (True,  True)   ← 本阶段要做的新方案

用法：python eval/retrieval_ab.py  [--layer A_routine,B_version]
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.services.retriever import Retriever  # noqa: E402

CONFIGS = [
    ("向量召回", dict(hybrid_recall=False, rerank=False)),
    ("向量+精排", dict(hybrid_recall=False, rerank=True)),
    ("混合召回", dict(hybrid_recall=True, rerank=False)),
    ("混合+精排", dict(hybrid_recall=True, rerank=True)),
]


def main() -> None:
    items = [json.loads(l) for l in (ROOT / "eval" / "eval_set.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    items = [it for it in items if it.get("expect")]
    if "--layer" in sys.argv:
        keep = set(sys.argv[sys.argv.index("--layer") + 1].split(","))
        items = [it for it in items if it.get("layer", "A_routine") in keep]

    r = Retriever()
    stats = {name: {"hit1": 0, "hit3": 0, "hit5": 0, "mrr": 0.0} for name, _ in CONFIGS}
    per_layer = {name: {} for name, _ in CONFIGS}
    rank_of_expect: dict[int, int | None] = {}
    top5_by_item: dict[int, dict[str, list[str]]] = {}
    t0 = time.perf_counter()

    for it in items:
        q_emb = r.embedder.embed_one(it["q"])          # 每题只算一次 embedding，4 个配置共用
        top5 = {}
        for name, kw in CONFIGS:
            hits = r.retrieve(it["q"], rerank=kw["rerank"], hybrid_recall=kw["hybrid_recall"], q_emb=q_emb)
            srcs = [h.doc_id for h in hits]
            top5[name] = srcs
            s = stats[name]
            s["hit1"] += int(any(it["expect"] in x for x in srcs[:1]))
            s["hit3"] += int(any(it["expect"] in x for x in srcs[:3]))
            s["hit5"] += int(any(it["expect"] in x for x in srcs[:5]))
            for i, x in enumerate(srcs[:5], 1):
                if it["expect"] in x:
                    s["mrr"] += 1 / i
                    break
            L = it.get("layer", "A_routine")
            per_layer[name].setdefault(L, [0, 0])
            per_layer[name][L][0] += int(any(it["expect"] in x for x in srcs[:5]))
            per_layer[name][L][1] += 1

        # 记录期望文档在「纯向量候选池」里的名次，用来说明精排到底有没有牌可打
        pool = r.retrieve(it["q"], rerank=False, hybrid_recall=False, top_k=20, q_emb=q_emb)
        rank_of_expect[it["id"]] = next((i for i, h in enumerate(pool, 1) if it["expect"] in h.doc_id), None)
        top5_by_item[it["id"]] = top5

    n = len(items)
    print(f"\n评测题数：{n}（只算有期望文档的题，C 层不参与）  用时 {time.perf_counter()-t0:.0f}s\n")
    print(f"{'配置':<10}{'Hit@1':>8}{'Hit@3':>8}{'Hit@5':>8}{'MRR':>8}")
    for name, _ in CONFIGS:
        s = stats[name]
        print(f"{name:<10}{s['hit1']/n:>8.1%}{s['hit3']/n:>8.1%}{s['hit5']/n:>8.1%}{s['mrr']/n:>8.3f}")

    print("\n分层 Hit@5：")
    for name, _ in CONFIGS:
        parts = [f"{L}={v[0]}/{v[1]}（{v[0]/max(v[1],1):.0%}）" for L, v in per_layer[name].items()]
        print(f"  {name:<10}" + "  ".join(parts))

    # top-5 变化明细：谁被救回、谁被挤掉
    base, new = "向量召回", "混合+精排"
    rescued, lost = [], []
    for it in items:
        a = top5_by_item[it["id"]][base]
        b = top5_by_item[it["id"]][new]
        ha = any(it["expect"] in x for x in a)
        hb = any(it["expect"] in x for x in b)
        if hb and not ha:
            rescued.append(it["id"])
        elif ha and not hb:
            lost.append(it["id"])
    print(f"\n{new} 相对 {base}：救回 {len(rescued)} 题 {rescued}；丢失 {len(lost)} 题 {lost}")

    # 精排单独的作用（同一候选池内）
    rescued_r, lost_r = [], []
    for it in items:
        a = top5_by_item[it["id"]]["混合召回"]
        b = top5_by_item[it["id"]][new]
        ha = any(it["expect"] in x for x in a)
        hb = any(it["expect"] in x for x in b)
        if hb and not ha:
            rescued_r.append(it["id"])
        elif ha and not hb:
            lost_r.append(it["id"])
    print(f"混合召回→加精排：救回 {len(rescued_r)} 题 {rescued_r}；丢失 {len(lost_r)} 题 {lost_r}")

    print("\n期望文档在「纯向量 top-20 候选池」里找不到（精排无从下手）的题：")
    expect_by_id = {it["id"]: it["expect"] for it in items}
    miss = [q for q, r in rank_of_expect.items() if r is None]
    print("  " + (", ".join(f"#{q}" for q in miss) or "无"))
    print("  其中靠混合召回进 top-5 的：" +
          (", ".join(f"#{q}" for q in miss
                     if any(expect_by_id[q] in x for x in top5_by_item[q][new])) or "无"))


if __name__ == "__main__":
    main()
