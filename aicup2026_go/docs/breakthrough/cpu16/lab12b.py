"""lab12 第 (3) 段的更正（原本平移方向寫反，印出的 0.4845 不對）：讀 lab12.npz 重算。
上限的意思：如果知道測試題裡哪幾題是同一位玩家、而且知道他「其他題」的真正殘差（要用到標籤），把這一題整個分佈平移回去，分數會到多少。
這不是可以做的方法（測試題沒有標籤），只用來看「玩家層級的固定偏差」佔了多少誤差。"""
import sys

import numpy as np

sys.path.insert(0, ".")
from src.meta_tied import score  # noqa: E402

S = "scratch"
z = np.load(f"{S}/cpu18/lab12.npz")
Lt, labt, pqt = z["Lt"], z["labt"], z["pqt"]
P = np.exp(Lt - Lt.max(1, keepdims=True))
P /= P.sum(1, keepdims=True)
er = P @ np.arange(10) - labt
up = np.unique(pqt)
idx = {p: np.nonzero(pqt == p)[0] for p in up}
base = score(Lt, labt).mean()
print(f"L 的合併 5 折：{base:.4f}")
for frac in (1.0, 0.5):
    corr = np.zeros_like(Lt)
    for p in up:
        ii = idx[p]
        tot = er[ii].sum()
        for i in ii:
            b = frac * (tot - er[i]) / max(len(ii) - 1, 1)   # 這位玩家其他題的平均殘差（級）
            q = np.interp(np.arange(10) + b, np.arange(10), P[i], left=0, right=0)   # 整個分佈往下移 b 級
            corr[i] = np.log(np.maximum(q, 1e-12))
    s = score(corr, labt).mean()
    print(f"扣掉 {frac:.0%} 的玩家偏差 → {s:.4f}（{s - base:+.4f}）")
