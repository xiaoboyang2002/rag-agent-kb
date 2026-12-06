"""人工抽检：打印指定题在各模式下的答案片段与引用，用于核对关键词/拒答判定是否可信。"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
data = json.loads((ROOT / "eval" / "reports" / "eval_20261129_0126_150.json").read_text(encoding="utf-8"))
R = data["results"]
ids = [int(x) for x in sys.argv[1].split(",")]
modes = sys.argv[2].split(",") if len(sys.argv) > 2 else ["no_rag", "rag", "rag_rerank"]
n = int(sys.argv[3]) if len(sys.argv) > 3 else 420
for i in ids:
    for m in modes:
        for r in R[m]:
            if r["id"] == i:
                ans = r["answer"].replace("\n", " ")
                print(f"===== #{i} [{m}] correct={r['correct']} refused={r['refused']} hit={r['hit']} src={r['sources'][:3]}")
                print("   Q:", r["q"])
                print("   A:", ans[:n], "..." if len(ans) > n else "")
