"""11/18 晚：還差在哪裡？用 L（v2026-11-18c，學的每一手權重＋3 種子）的合併 5 折預測做誤差分析（只用 CPU、只用有標籤的玩家）。
  (1) 各等級的分數、混淆矩陣（真的 → 猜的）
  (2) 每題盤數 5／10／15／20，以及「把這位玩家的盤全部放進一題」（25、30、40 盤）會到多少——更多盤的上限
  (3) 玩家層級的固定偏差：同一位玩家各題的期望等級殘差有多一致；假如能扣掉（用同一位玩家的「其他題」估），分數會到多少
"""
import sys
import time

import numpy as np

sys.path.insert(0, ".")
import json  # noqa: E402

from src.meta_matchmaking import decide, load_evidence  # noqa: E402
from src.meta_pool import cv_folds, fit_recipe, load_members, predict  # noqa: E402
from src.meta_tied import per_player_se, score  # noqa: E402
from src.rank_metric import LEVEL_ORDER  # noqa: E402

S = "scratch"
rec = json.load(open(f"{S}/rel16b/mm/mm_choice.json"))
ev = load_evidence([tuple(e) for e in rec["evidence"]])
t0 = time.time()
mem, pool = load_members(ev, likc_bins=False, learned=True)
qt, labt, pqt, f = cv_folds(pool, 5)
pf = np.array([f[int(p)] for p in pqt])
allp = np.unique(pool["player"])
rng = np.random.default_rng(5)
# 「全部的盤」題：每位測試玩家各做 n = 25、30、40（盤數夠才做；每個 n 抽 10 題）
big = {n: ([], [], []) for n in (25, 30, 40)}
for p in np.unique(pqt):
    g = np.nonzero(pool["player"] == p)[0]
    for n in big:
        if len(g) >= n:
            for _ in range(10):
                big[n][0].append(rng.choice(g, n, replace=False))
                big[n][1].append(int(pool["y"][g[0]]))
                big[n][2].append(int(p))
Lt = np.zeros((len(qt), 10))
Lb = {n: np.zeros((len(v[0]), 10)) for n, v in big.items()}
for k in range(5):
    te = np.nonzero(pf == k)[0]
    trp = np.array([p for p in allp if f.get(int(p), -1) != k])
    mk = [dict(m, Fp=m["Fp_fold"][k]) for m in mem]
    ws, mm, th = fit_recipe(mk, pool, trp, (1, 11, 21))
    Lt[te] = predict(mk, ws, mm, th, [m["Fp"] for m in mk], [m["Gp"] for m in mk], pool["hd"], [qt[i] for i in te])
    for n, (qs, _, pl) in big.items():
        sel = np.nonzero(np.array([f.get(int(p), -1) == k for p in pl]))[0]
        if len(sel):
            Lb[n][sel] = predict(mk, ws, mm, th, [m["Fp"] for m in mk], [m["Gp"] for m in mk], pool["hd"], [qs[i] for i in sel])
    print(f"折 {k} [{time.time() - t0:.0f}s]", flush=True)
np.savez(f"{S}/cpu18/lab12.npz", Lt=Lt, labt=labt, pqt=pqt, **{f"Lb{n}": Lb[n] for n in Lb})

sc = score(Lt, labt)
nq = np.array([len(q) for q in qt])
print(f"\n全部 {sc.mean():.4f}（{len(qt)} 題、{len(np.unique(pqt))} 位）")
print("== (1) 各等級 ==")
d = decide(Lt)
for c in range(10):
    m = labt == c
    row = np.bincount(d[m], minlength=10) / m.sum()
    print(f"  {LEVEL_ORDER[c]:>2}：分數 {sc[m].mean():.3f}  猜對 {row[c]:.2f}  猜成 " +
          " ".join(f"{LEVEL_ORDER[j]}:{row[j]:.2f}" for j in range(10) if row[j] >= 0.05 and j != c))
print("== (2) 每題盤數 ==")
for n in (5, 10, 15, 20):
    print(f"  {n} 盤：{sc[nq == n].mean():.4f}（{(nq == n).sum()} 題）")
for n, (qs, lab, pl) in big.items():
    s = score(Lb[n], np.array(lab))
    print(f"  {n} 盤（同一位玩家的盤全部放進來，{len(np.unique(pl))} 位）：{s.mean():.4f}")
print("== (3) 玩家層級的固定偏差 ==")
P = np.exp(Lt - Lt.max(1, keepdims=True))
P /= P.sum(1, keepdims=True)
er = P @ np.arange(10) - labt                                          # 期望等級的殘差（級）
up = np.unique(pqt)
idx = {p: np.nonzero(pqt == p)[0] for p in up}
pm = np.array([er[idx[p]].mean() for p in up])
within = np.mean([er[idx[p]].var() for p in up])
print(f"  殘差：玩家平均的標準差 {pm.std():.2f} 級、同一位玩家各題之間 {np.sqrt(within):.2f} 級")
# 用同一位玩家「其他題」的平均殘差平移這一題（留一）——上限：如果知道哪幾題是同一個人
# 注意：下面的平移方向寫反了（lab12.out 印的 0.4845 不對）；更正版在 lab12b.py（0.9327）
corr = np.zeros_like(Lt)
for p in up:
    ii = idx[p]
    tot = er[ii].sum()
    for i in ii:
        b = (tot - er[i]) / max(len(ii) - 1, 1)
        sh = -b
        # 把整個分佈沿等級平移 sh 級（線性內插）
        x = np.arange(10) - sh
        corr[i] = np.log(np.maximum(np.interp(np.arange(10), x, P[i], left=0, right=0), 1e-12))
s2 = score(corr, labt)
print(f"  上限：扣掉同一位玩家其他題的平均殘差 → {s2.mean():.4f}（{s2.mean() - sc.mean():+.4f}）")
