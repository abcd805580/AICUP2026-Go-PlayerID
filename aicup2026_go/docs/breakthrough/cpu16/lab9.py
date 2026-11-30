"""11/18 實驗 2 的確認：Vdl（likc 依難度分三組）是挑出來的最好一組，要換折、換測試題再看一次，並看學到的權重合不合理。
  (1) 全部 985 位上學的每盤合併權重：三組 likc 的權重（目標／對手）
  (2) 換一組折（player_folds seed=7）、換一組測試題（seed=3）：V0 vs Vdl vs Vdl+多抽題（每位 3×40 題）
"""
import sys
import time

import numpy as np

import lab6
import lab7
from src.meta_tied import fit_weights, per_player_se, question_tensor, score

t0 = time.time()
print("== (1) 權重 ==")
mem, base = lab6.load_pool_ext("Vdl")
qs, lab, _ = lab7.qset(base, 40, 1)
n = np.array([len(q) for q in qs], float)
for k, m in zip(lab7.BK, mem):
    w = fit_weights(question_tensor(m["F"], qs), lab, n, m["use"], m["beta"], 0.001)
    print(f"  {k}：" + "  ".join(f"{m['cn'][u]} {x:+.2f}" for u, x in zip(m["use"], w)), flush=True)

print("== (2) 換折、換測試題 ==")
res = {}
for v, seeds in (("V0", (1,)), ("Vdl", (1,)), ("Vdl+R1", (1, 11, 21))):
    mem, base = lab6.load_pool_ext(v.split("+")[0])
    qt, labt, pqt = lab7.qset(base, 80, 3)
    up = np.unique(pqt)
    rng = np.random.default_rng(7)
    perm = rng.permutation(up)
    fold_of = {p: i % 5 for i, p in enumerate(perm)}
    pf = np.array([fold_of[p] for p in pqt])
    allp = np.unique(base["player"])
    sc = np.zeros(len(qt))
    for k in range(5):
        te = np.nonzero(pf == k)[0]
        trp = np.array([p for p in allp if fold_of.get(p, -1) != k])
        o = lab7.run_fold(mem, base, trp, ([qt[i] for i in te], labt[te]), seeds=seeds)
        sc[te] = score(o["L"], labt[te])
    res[v] = sc
    src = np.array([base["src"][q[0]] for q in qt])
    line = f"  {v:7s} 全部 {sc.mean():.4f}  保留 {sc[src == 0].mean():.4f}  驗證 {sc[src == 1].mean():.4f}"
    if v != "V0":
        d = sc - res["V0"]
        line += f" | 對 V0 {d.mean():+.4f} ± {per_player_se(d, pqt):.4f}（保留 {d[src == 0].mean():+.4f}、驗證 {d[src == 1].mean():+.4f}）"
    print(line + f"  [{time.time() - t0:.0f}s]", flush=True)
