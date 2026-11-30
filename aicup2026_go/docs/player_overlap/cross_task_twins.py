"""cross_task_overlap 的後續：競賽二測試題之間，有沒有「同一位玩家出了兩題」？只印統計。"""
import json
import sys
from pathlib import Path

import numpy as np

d = Path(sys.argv[1])
z = np.load(d / "cross_task_overlap.npz")
rep = json.loads((d / "cross_task_overlap.json").read_text(encoding="utf-8"))
seg = z["seg"]
segs = list(dict.fromkeys(seg.tolist()))
share = {s: float((seg == s).mean()) for s in segs}
print("候選池各段的比例", {s: round(v, 3) for s, v in share.items()})
for w in ("task1", "tuned"):
    r = rep["by_weights"][w]
    nk = rep["n_ctrl"]
    print(f"[{w}] 負對照：第一名落在哪一段", {s: round(c / nk, 3) for s, c in r["neg_top_segment"].items()})
    thr99 = float(np.percentile(z[f"{w}_ctrl_neg_margin"], 99))
    for sp in ("public", "private"):
        n = f"t2test_{sp}"
        arg, mar = z[f"{w}_{n}_arg"], z[f"{w}_{n}_margin"]
        top_seg = seg[arg]
        cols = np.nonzero(seg == n)[0]
        pos = {int(c): i for i, c in enumerate(cols)}                 # 池裡的欄位 → 第幾題
        same = top_seg == n
        partner = np.array([pos.get(int(a), -1) for a in arg])
        mutual = [(i, int(partner[i])) for i in range(len(arg)) if partner[i] > i and partner[partner[i]] == i]
        print(f"[{w}] {n}：第一名落在哪一段", {s: round(float((top_seg == s).mean()), 3) for s in segs})
        print(f"      第一名是同一份測試檔的別題：{int(same.sum())} 題（{same.mean():.3f}；負對照約 {r['neg_top_segment'][n] / nk:.3f}）｜"
              f"互為第一名的題目對：{len(mutual)} 對｜其中兩邊的差都超過負對照 99%：{sum(1 for i, j in mutual if mar[i] > thr99 and mar[j] > thr99)} 對、"
              f"至少一邊超過：{sum(1 for i, j in mutual if mar[i] > thr99 or mar[j] > thr99)} 對")
        other = "t2test_private" if sp == "public" else "t2test_public"
        print(f"      第一名是另一份測試檔的題目：{int((top_seg == other).sum())} 題（負對照約 {r['neg_top_segment'][other] / nk:.3f}）｜"
              f"競賽一候選庫：{int(np.isin(top_seg, ['t1cand_public', 't1cand_private']).sum())} 題（負對照約 {(r['neg_top_segment']['t1cand_public'] + r['neg_top_segment']['t1cand_private']) / nk:.3f}）")
