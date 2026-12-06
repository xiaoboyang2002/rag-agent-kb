"""导出需要人工复核的样本：A/B 层所有错题、含拒答措辞的 A/B 答案、C 层所有非拒答答案、C 层拒答答案抽样。"""
import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
data = json.loads((ROOT / "eval" / "reports" / "eval_20261129_0126_150.json").read_text(encoding="utf-8"))
R = data["results"]
out = []
N = 300


def dump(r, m, tag):
    ans = r["answer"].replace("\n", " ")
    out.append(f"===== #{r['id']} [{m}] {tag} correct={r['correct']} refused={r['refused']} hit={r['hit']} src={[s for s in r['sources'][:2]]}")
    out.append("   Q: " + r["q"])
    out.append("   A: " + ans[:N] + ("..." if len(ans) > N else ""))


out.append("######## 1. A/B 层：RAG 两组的错题 + 含拒答措辞的答案")
for m in ("rag", "rag_rerank"):
    for r in R[m]:
        if r["hit"] is not None and (not r["correct"] or r["refused"]):
            dump(r, m, "WRONG" if not r["correct"] else "KB-REFUSED")

out.append("\n######## 2. A/B 层：纯 LLM 的错题（B 层重点看是否过时/编造）")
for r in R["no_rag"]:
    if r["hit"] is None:
        continue
    kw = next(json.loads(l)["keywords"] for l in (ROOT / "eval" / "eval_set.jsonl").read_text(encoding="utf-8").splitlines()
              if l.strip() and json.loads(l)["id"] == r["id"])
    a = r["answer"].lower()
    miss = [g for g in kw if not any(k.lower() in a for k in g)]
    if not r["correct"]:
        dump(r, "no_rag", f"WRONG miss={miss}")

out.append("\n######## 3. C 层：RAG 两组未拒答（判为幻觉）的题 + 纯 LLM 拒答的题")
for m in ("no_rag", "rag", "rag_rerank"):
    for r in R[m]:
        if r["hit"] is None and r["refused"] != (m == "no_rag"):
            dump(r, m, "NOT-REFUSED" if m != "no_rag" else "REFUSED")

out.append("\n######## 4. C 层：RAG+精排 拒答答案随机抽样 12 条（看拒答后有没有接着编配置）")
random.seed(7)
pool = [r for r in R["rag_rerank"] if r["hit"] is None and r["refused"]]
for r in random.sample(pool, 12):
    dump(r, "rag_rerank", "REFUSED")

(ROOT / "eval" / "reports" / "_review_150.txt").write_text("\n".join(out), encoding="utf-8")
print(len(out), "lines")
