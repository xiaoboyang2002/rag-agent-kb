"""对比两份同评测集的报告（旧 vs 新），列出逐题翻转与分层汇总。不调用 LLM。

用法：python eval/compare_reports.py <旧.json> <新.json> [模式A 模式B ...]
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

LAYER = {"A_routine": "A", "B_version": "B", "C_refuse": "C"}


def load(p: str) -> dict:
    return json.loads(Path(p).read_text(encoding="utf-8"))["results"]


def main() -> None:
    old, new = load(sys.argv[1]), load(sys.argv[2])
    modes = sys.argv[3:] or sorted(set(old) & set(new))
    for m in modes:
        o = {r["id"]: r for r in old[m]}
        n = {r["id"]: r for r in new[m]}
        ids = sorted(set(o) & set(n))
        gained = [i for i in ids if n[i]["correct"] and not o[i]["correct"]]
        lost = [i for i in ids if o[i]["correct"] and not n[i]["correct"]]
        print(f"\n===== 模式 {m}（{len(ids)} 题）")
        print(f"  正确率 {sum(o[i]['correct'] for i in ids)/len(ids):.1%} → {sum(n[i]['correct'] for i in ids)/len(ids):.1%}")
        for L in ("A_routine", "B_version", "C_refuse"):
            sub = [i for i in ids if n[i].get("layer", L) == L]
            if not sub:
                continue
            a = sum(o[i]["correct"] for i in sub) / len(sub)
            b = sum(n[i]["correct"] for i in sub) / len(sub)
            print(f"    {LAYER[L]} 层 {len(sub)} 题：{a:.1%} → {b:.1%}")
        print(f"  变对：{['#'+str(i) for i in gained] or '无'}")
        print(f"  变错：{['#'+str(i) for i in lost] or '无'}")


if __name__ == "__main__":
    main()
