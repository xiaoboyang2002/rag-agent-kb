"""随机抽样“判对”的题做假阳性抽检：python eval/spot_check.py <mode> <layer> <n> [seed]"""
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
mode, layer, n = sys.argv[1], sys.argv[2], int(sys.argv[3])
seed = int(sys.argv[4]) if len(sys.argv) > 4 else 1
rep = sorted((ROOT / "eval" / "reports").glob("eval_*_rejudged.json"))[-1]
R = json.loads(rep.read_text(encoding="utf-8"))["results"][mode]
pool = [r for r in R if r["layer"] == layer and r["correct"]]
random.seed(seed)
for r in random.sample(pool, n):
    ans = r["answer"].replace("\n", " ")
    print(f"===== #{r['id']} hit={r['hit']} src={[s for s in r['sources'][:2]]}")
    print("   Q:", r["q"])
    print("   A:", ans[:380], "..." if len(ans) > 380 else "")
