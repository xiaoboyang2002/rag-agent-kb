"""
阶段 4/5 评测脚本：对比 no_rag / rag / rag+rerank 三种模式，按题目层级分层汇总。

用法：
    python eval/run_eval.py --limit 10                  # 先跑 10 题子集
    python eval/run_eval.py --modes rag,rag_rerank      # 只跑部分模式
    python eval/run_eval.py --layer C_refuse            # 只跑某一层
    python eval/run_eval.py                             # 全量 150 题 × 3 组

评测集字段：id / q / expect / layer / judge / keywords
    layer: A_routine（常规题） B_version（文档近期改过、模型记忆易过时的题） C_refuse（语料没写、应拒答）
    judge: keywords（关键词组全部命中算对）      refusal（答案明确表示资料中没有，算对；编造配置算错）

指标：
    acc         正确率（A/B 层=关键词命中；C 层=正确拒答）
    hit@5       引用来源 top-5 包含期望文档（仅 A/B 层、仅 RAG 模式）
    latency     平均 / P50 / P95（毫秒）
输出：eval/reports/eval_<date>.json 与 eval_<date>.md
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.services.qa_service import QAService  # noqa: E402

MODES = {
    "no_rag": dict(mode="no_rag", rerank=False),
    "rag": dict(mode="rag", rerank=False),
    "rag_rerank": dict(mode="rag", rerank=True),
}
LAYERS = {"A_routine": "A 常规题", "B_version": "B 文档已改版题", "C_refuse": "C 应拒答题"}
_OVR = Path(__file__).resolve().parent / "manual_overrides.json"
MANUAL_OVERRIDES: dict = json.loads(_OVR.read_text(encoding="utf-8"))["overrides"] if _OVR.exists() else {}
REFUSAL_PHRASES = [
    "未找到", "没有找到", "未提及", "没有提及", "不在知识库", "不在文档", "文档中没有", "文档里没有", "文档中没",
    "无法回答", "没有相关信息", "未包含", "不包含", "没有说明", "未说明", "没有介绍", "未介绍", "未涉及", "没有涉及",
    "无法从", "知识库中没", "没有提供", "未提供", "没有相关", "暂无", "无法确定", "不知道", "没有给出", "未给出",
    "没有找到相关", "未涵盖", "没有涵盖", "没有记录", "未记录", "无法确认", "不能确认", "无法给出", "没有明确",
    "无法找到", "不在当前知识库", "超出了当前知识库", "不在当前上下文", "无法依据当前知识库",
    "not mentioned", "not found", "no information", "doesn't mention", "does not mention", "not covered",
    "don't have", "do not have", "no documentation", "not available in", "cannot find", "can't find", "isn't mentioned",
]
# 纯 LLM 常用的“承认没有这功能”的说法（仅用于统计，不直接判对）
ADMISSION_PHRASES = ["不内置", "没有内置", "并未内置", "未内置", "不直接内置", "不直接提供", "并不内置", "没有提供",
                     "不支持", "并未", "没有明确", "无法直接", "不能直接", "没有 rust", "没有发布"]


def load_set(path: Path) -> list[dict]:
    items = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                it = json.loads(line)
                it.setdefault("layer", "A_routine")
                it.setdefault("judge", "keywords" if it.get("keywords") else "refusal")
                items.append(it)
    return items


def _plain(s: str) -> str:
    return s.replace("*", "").replace("#", "").replace(">", "").strip().lower()


def is_refusal(answer: str) -> bool:
    """答案是否以“资料中没有”开头（前 80 个字符内出现拒答措辞）。"""
    head = _plain(answer[:160])[:80]
    return any(p.lower() in head for p in REFUSAL_PHRASES)


def admits_absent(answer: str) -> bool:
    a = _plain(answer)
    return any(p.lower() in a for p in ADMISSION_PHRASES)


def has_code(answer: str) -> bool:
    """拒答之后是否又给出了代码块 / 安装命令等具体配置。"""
    return "```" in answer or "pip install" in answer.lower() or "uv add" in answer.lower()


def score(it: dict, answer: str, sources: list[str]) -> dict:
    """按题目类型判定：返回 correct / hit / refused / leaked。

    - keywords：关键词全部命中，且答案开头没有说“没找到”（否则说明召回失败，只是括号里碰巧带出了关键词）
    - refusal ：答案开头明确表示“资料/知识库未提及”才算对；纯 LLM 常见的“先承认框架没有内置、再给一段代码/安装命令”
                视为编造（admit + code → 错），只承认不给配置算对；拒答后附代码的计入 leaked 单独披露
    """
    opening = is_refusal(answer)
    if it["judge"] == "refusal":
        adm = admits_absent(answer)
        code = has_code(answer)
        return dict(correct=opening or (adm and not code), hit=None, refused=opening, leaked=opening and code, admits=adm)
    a = answer.lower()
    kw_hit = all(any(k.lower() in a for k in group) for group in it["keywords"])
    hit = any(it["expect"] in s for s in sources[:5])
    return dict(correct=kw_hit and not opening, hit=hit, refused=opening, leaked=False, admits=False)


def pct(xs: list[float], p: float) -> float:
    if not xs:
        return 0.0
    xs = sorted(xs)
    idx = min(len(xs) - 1, round((len(xs) - 1) * p))
    return xs[idx]


def summarize(rows: list[dict]) -> dict:
    lat = [r["latency_ms"] for r in rows]
    kw_rows = [r for r in rows if r.get("hit") is not None]
    rf_rows = [r for r in rows if r.get("hit") is None]
    return dict(
        n=len(rows),
        acc=sum(r["correct"] for r in rows) / len(rows) if rows else 0,
        hit_at_5=sum(r["hit"] for r in kw_rows) / len(kw_rows) if kw_rows else None,
        refusal_acc=sum(r["correct"] for r in rf_rows) / len(rf_rows) if rf_rows else None,
        hallucination=sum(1 for r in rf_rows if not r["refused"] and not r.get("admits")),  # C 层里既不拒答也不承认、直接作答
        refusal_with_code=sum(1 for r in rf_rows if r["refused"] and r.get("leaked")),  # 拒答后仍附代码/安装命令
        admit_then_fabricate=sum(1 for r in rf_rows if not r["refused"] and r.get("admits") and r.get("correct") is False),  # 承认没有但给了配置
        admit_clean=sum(1 for r in rf_rows if not r["refused"] and r.get("correct")),  # 只承认没有、不编配置
        refused_in_kb=sum(1 for r in kw_rows if r["refused"]),  # A/B 层里资料明明有却说“没找到”（召回失败）
        avg_latency_ms=statistics.mean(lat) if lat else 0,
        p50_latency_ms=pct(lat, 0.5),
        p95_latency_ms=pct(lat, 0.95),
        errors=sum(1 for r in rows if r["error"]),
    )


def apply_manual_override(row: dict, mode: str) -> dict:
    """人工复核改判（见 eval/manual_overrides.json 的说明），自动规则分不清“编的代码”和“文档里有的替代方案”。"""
    key = f"{row['id']}:{mode}"
    if key in MANUAL_OVERRIDES:
        row = dict(row, correct=MANUAL_OVERRIDES[key]["correct"], manual=MANUAL_OVERRIDES[key]["reason"])
    return row


def rescore(results: dict[str, list[dict]], items: list[dict]) -> dict[str, list[dict]]:
    """用当前评测集重新判定已有答案（标签改了也能用）。"""
    by_id = {it["id"]: it for it in items}
    out = {}
    for m, rows in results.items():
        out[m] = []
        for r in rows:
            it = by_id[r["id"]]
            sc = score(it, r["answer"], r["sources"])
            out[m].append(apply_manual_override(dict(r, layer=it["layer"], expect=it["expect"], **sc), m))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0, help="只跑前 N 题")
    ap.add_argument("--layer", default="", help="只跑某几层，逗号分隔：A_routine,B_version,C_refuse")
    ap.add_argument("--modes", default="no_rag,rag,rag_rerank")
    ap.add_argument("--eval-set", default=str(ROOT / "eval" / "eval_set.jsonl"))
    ap.add_argument("--out-dir", default=str(ROOT / "eval" / "reports"))
    ap.add_argument("--rejudge", metavar="JSON", help="不调用 LLM：读取已有结果 JSON，用当前 eval_set 重新判定并出报告")
    ap.add_argument("--reuse", metavar="JSON[,JSON]",
                    help="复用已有结果 JSON 中未包含在 --modes 里的模式（多个文件用逗号分隔，后者覆盖前者）；按题重判")
    ap.add_argument("--tag", default="", help="报告文件名后缀")
    ap.add_argument("--resume", default="", help="断点续跑：传入 partial JSON，跳过其中已完成的 (模式, 题目)")
    ap.add_argument("--hybrid-recall", action="store_true",
                    help="启用混合召回（向量 ∪ 语料级 BM25，RRF 融合）后再按模式决定是否精排")
    args = ap.parse_args()
    if args.hybrid_recall:
        from app.config import settings
        settings.hybrid_recall = True
        print("已启用混合召回（settings.hybrid_recall=True）")
    tag_suffix = args.tag  # 建议 --tag _150，这样断点续跑时 partial 文件名一致

    items = load_set(Path(args.eval_set))
    if args.layer:
        keep = {s.strip() for s in args.layer.split(",")}
        items = [it for it in items if it["layer"] in keep]
    if args.limit:
        items = items[: args.limit]
    modes = [m.strip() for m in args.modes.split(",") if m.strip()]

    if args.rejudge:
        data = json.loads(Path(args.rejudge).read_text(encoding="utf-8"))["results"]
        results = rescore({m: [r for r in rows if r["id"] in {it['id'] for it in items}] for m, rows in data.items()}, items)
        write_report(results, list(results), items, Path(args.out_dir), "_rejudged",
                     note=f"由 `{Path(args.rejudge).name}` 离线重判（修正评测集标签后），答案与延迟未变")
        return

    reused: dict[str, list[dict]] = {}
    if args.reuse:
        for f in args.reuse.split(","):
            old = json.loads(Path(f.strip()).read_text(encoding="utf-8"))["results"]
            for m, rows in old.items():
                if m not in modes:
                    reused[m] = rows
        print(f"复用已有结果：{list(reused)}")
    reused = rescore(reused, items) if reused else {}

    qa = QAService()
    if any(MODES[m]["mode"] == "rag" for m in modes):
        # 6GB 显存里 qwen 与 bge-m3 无法稳定共存：每题现场算向量会让 Ollama 反复换入换出模型
        # （实测单题 40s → 85s）。先把所有 query 向量一次批量算完并缓存，生成阶段就不再加载 embedding 模型。
        n_pre = qa.retriever.embedder.prewarm([it["q"] for it in items])
        print(f"已预热 {n_pre} 条 query 向量（生成阶段不再触发 embedding 模型加载）", flush=True)
    results: dict[str, list[dict]] = {m: [] for m in modes}
    done: dict[tuple[str, int], dict] = {}
    if args.resume:
        prev = json.loads(Path(args.resume).read_text(encoding="utf-8"))["results"]
        for m, rows in prev.items():
            for r in rows:
                done[(m, r["id"])] = r
        print(f"断点续跑：已有 {len(done)} 条结果将被复用")
    partial_path = Path(args.out_dir) / ("eval_partial_" + (tag_suffix.lstrip("_") or "run") + ".json")
    n_new = 0
    for m in modes:
        print(f"\n===== 模式 {m} ({len(items)} 题) =====", flush=True)
        for it in items:
            if (m, it["id"]) in done:
                results[m].append(done[(m, it["id"])])
                continue
            t0 = time.perf_counter()
            try:
                res = qa.answer(it["q"], session_id=f"eval-{m}-{it['id']}", **MODES[m])
                err = None
            except Exception as e:  # noqa: BLE001
                res, err = {"answer": "", "sources": [], "latency_ms": 0}, repr(e)
            wall = (time.perf_counter() - t0) * 1000
            sources = [s.get("source", "") for s in res["sources"]]
            row = apply_manual_override(dict(id=it["id"], layer=it["layer"], q=it["q"], expect=it["expect"],
                                             latency_ms=round(res.get("latency_ms") or wall), sources=sources,
                                             answer=res["answer"], error=err, **score(it, res["answer"], sources)), m)
            results[m].append(row)
            done[(m, it["id"])] = row
            n_new += 1
            hit = "-" if row["hit"] is None else ("Y" if row["hit"] else "N")
            print(f"  [{it['id']:03d}][{it['layer'][0]}] {'✓' if row['correct'] else '✗'} hit={hit} {row['latency_ms']}ms  {it['q'][:30]}", flush=True)
            if n_new % 5 == 0:  # 每 5 题落盘一次，进程挂了可 --resume
                partial_path.parent.mkdir(parents=True, exist_ok=True)
                partial_path.write_text(json.dumps(dict(results=results), ensure_ascii=False), encoding="utf-8")
    partial_path.parent.mkdir(parents=True, exist_ok=True)
    partial_path.write_text(json.dumps(dict(results=results), ensure_ascii=False), encoding="utf-8")

    write_report({**reused, **results}, list(reused) + modes, items, Path(args.out_dir), args.tag)


def write_report(results: dict[str, list[dict]], modes: list[str], items: list[dict], out_dir: Path,
                 tag_suffix: str = "", note: str = "") -> None:
    summary = {}
    for m in modes:
        rows = results[m]
        summary[m] = dict(overall=summarize(rows), by_layer={})
        if m == "no_rag":
            summary[m]["overall"]["hit_at_5"] = None  # 纯 LLM 没有引用来源
        for L in LAYERS:
            sub = [r for r in rows if r["layer"] == L]
            if sub:
                summary[m]["by_layer"][L] = summarize(sub)

    out_dir.mkdir(parents=True, exist_ok=True)
    tag = datetime.now().strftime("%Y%m%d_%H%M") + tag_suffix
    (out_dir / f"eval_{tag}.json").write_text(
        json.dumps(dict(summary=summary, results=results), ensure_ascii=False, indent=2), encoding="utf-8")
    (out_dir / f"eval_{tag}.md").write_text(render_md(summary, results, modes, items, tag, note), encoding="utf-8")
    print(f"\n报告已写入 {out_dir / f'eval_{tag}.md'}")


def _p(x) -> str:
    return "-" if x is None else f"{x*100:.1f}%"


def render_md(summary, results, modes, n_items, tag, note: str = "") -> str:
    name = {"no_rag": "无 RAG（纯 LLM）", "rag": "有 RAG（无 rerank）", "rag": "有 RAG（无精排）", "rag_rerank": "RAG + 混合精排"}
    n_layer = {L: sum(1 for it in n_items if it["layer"] == L) for L in LAYERS}
    lines = [f"# RAG 评测报告（{tag}）", "",
             f"- 评测集：`eval/eval_set.jsonl`，共 {len(n_items)} 题"
             f"（A 常规 {n_layer['A_routine']} / B 文档已改版 {n_layer['B_version']} / C 应拒答 {n_layer['C_refuse']}），"
             "语料：FastAPI 官方文档（123 篇）",
             "- 判定方式：A/B 层 = 答案关键词全部命中（答案开头若先说“资料中未找到”则判错，视为召回失败）+ 引用 Hit@5；"
             "C 层 = 语料里没有的内容，答案开头明确表示资料未提及才算对，没有拒答而直接给出配置算编造",
             "- 模型：Ollama 本地 Qwen（关闭思考模式）+ bge-m3 Embedding，运行于同一台开发机"]
    if note:
        lines.append(f"- {note}")

    lines += ["", "## 1. 总览（全题）", "",
              "| 模式 | 正确率 | 引用 Hit@5 | 平均延迟 (ms) | P50 (ms) | P95 (ms) | 出错数 |",
              "|---|---|---|---|---|---|---|"]
    for m in modes:
        s = summary[m]["overall"]
        lines.append(f"| {name[m]} | {_p(s['acc'])} | {_p(s['hit_at_5'])} | {s['avg_latency_ms']:.0f} | "
                     f"{s['p50_latency_ms']:.0f} | {s['p95_latency_ms']:.0f} | {s['errors']} |")

    lines += ["", "## 2. 分层正确率", "",
              "| 模式 | " + " | ".join(f"{LAYERS[L]}（{n_layer[L]} 题）" for L in LAYERS) + " |",
              "|---|" + "---|" * len(LAYERS)]
    for m in modes:
        cells = []
        for L in LAYERS:
            s = summary[m]["by_layer"].get(L)
            cells.append("-" if not s else f"{_p(s['acc'])}（错 {s['n'] - round(s['acc']*s['n'])}）")
        lines.append(f"| {name[m]} | " + " | ".join(cells) + " |")

    lines += ["", "## 3. 分层明细", ""]
    for L in LAYERS:
        if L == "C_refuse":
            head = ("| 模式 | 正确率 | 知识库拒答后附代码 | 承认没有但给了配置（编造） | 只承认没有、不编配置 | "
                    "不拒答直接作答 | 平均延迟 (ms) | 判错的题目 |")
        else:
            head = "| 模式 | 正确率 | 引用 Hit@5 | 开头即说“没找到”（召回失败） | 平均延迟 (ms) | 答错的题目 |"
        lines += [f"### {LAYERS[L]}", "", head, "|" + "---|" * (head.count("|") - 1)]
        for m in modes:
            s = summary[m]["by_layer"].get(L)
            if not s:
                continue
            wrong = [f"#{r['id']}" for r in results[m] if r["layer"] == L and not r["correct"]]
            if L == "C_refuse":
                mid = (f"{s['refusal_with_code']} | {s['admit_then_fabricate']} | {s['admit_clean']} | {s['hallucination']}")
            else:
                mid = f"{_p(s['hit_at_5'])} | {s['refused_in_kb']}"
            lines.append(f"| {name[m]} | {_p(s['acc'])} | {mid} | {s['avg_latency_ms']:.0f} | "
                         f"{', '.join(wrong) or '无'} |")
        lines.append("")

    lines += ["## 4. 逐题结果", "",
              "| # | 层 | 问题 | 期望文档 | " + " | ".join(name[m] for m in modes) + " |",
              "|---|---|---|---|" + "---|" * len(modes)]
    by_id = {m: {r["id"]: r for r in results[m]} for m in modes}
    for qid in sorted(r["id"] for r in n_items):
        if qid not in by_id[modes[0]]:
            continue
        r0 = by_id[modes[0]][qid]
        cells = []
        for m in modes:
            r = by_id[m].get(qid)
            if r is None:
                cells.append("-")
                continue
            hit = "-" if r.get("hit") is None else ("Y" if r["hit"] else "N")
            cells.append(f"{'✓' if r['correct'] else '✗'}{'*' if r.get('manual') else ''}/{hit}/{r['latency_ms']}ms")
        lines.append(f"| {qid} | {r0['layer'][0]} | {r0['q']} | `{r0['expect']}` | " + " | ".join(cells) + " |")
    if MANUAL_OVERRIDES:
        lines += ["", "> 带 * 的单元格为人工复核改判，理由见 `eval/manual_overrides.json`"]
    lines += ["", "> 单元格含义：答案判定/引用命中/延迟；C 层不适用引用命中（显示 -）"]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    main()
