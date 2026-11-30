"""11/18～19 實驗 5：學的每一手權重（likw，notebook 27.1）vs F（依難度分三組，v2026-11-18b）vs A 的配方，同折同題配對比較。
整條流程都在折內學（meta_pool.fit_recipe）；學的那一版每一折用那一折自己學的 likw。"""
import json
import sys
import time

import numpy as np

sys.path.insert(0, ".")
from src.meta_matchmaking import load_evidence  # noqa: E402
from src.meta_pool import cv_folds, fit_recipe, load_members, predict  # noqa: E402
from src.meta_tied import per_player_se, score  # noqa: E402

S = "scratch"
rec = json.load(open(f"{S}/rel16b/mm/mm_choice.json"))
ev = load_evidence([tuple(e) for e in rec["evidence"]])
t0 = time.time()
cfg = {"A 的配方": (dict(likc_bins=False, learned=False), (1,)),
       "F：分三組＋3 種子": (dict(likc_bins=True, learned=False), (1, 11, 21)),
       "學的權重＋3 種子": (dict(likc_bins=False, learned=True), (1, 11, 21)),
       "學的權重＋1 種子": (dict(likc_bins=False, learned=True), (1,))}
mems = {k: load_members(ev, **v[0]) for k, v in cfg.items()}
pool = mems["A 的配方"][1]
qt, labt, pqt, f = cv_folds(pool, 5)
pf = np.array([f[int(p)] for p in pqt])
allp = np.unique(pool["player"])
src = np.array([pool["src"][q[0]] for q in qt])
sc = {k: np.zeros(len(qt)) for k in cfg}
for k in range(5):
    te = np.nonzero(pf == k)[0]
    trp = np.array([p for p in allp if f.get(int(p), -1) != k])
    qk = [qt[i] for i in te]
    for name, (_, seeds) in cfg.items():
        mem = [dict(m, Fp=m["Fp_fold"][k]) if "Fp_fold" in m else m for m in mems[name][0]]
        ws, mm, th = fit_recipe(mem, pool, trp, seeds)
        sc[name][te] = score(predict(mem, ws, mm, th, [m["Fp"] for m in mem], [m["Gp"] for m in mem], pool["hd"], qk), labt[te])
    print(f"折 {k}：" + "  ".join(f"{n} {sc[n][te].mean():.4f}" for n in cfg) + f"  [{time.time() - t0:.0f}s]", flush=True)
base = sc["A 的配方"]
for name in cfg:
    d = sc[name] - base
    print(f"{name:12s} {sc[name].mean():.4f}  對 A 的配方 {d.mean():+.4f} ± {per_player_se(d, pqt):.4f}"
          f"（保留 {d[src == 0].mean():+.4f}、驗證 {d[src == 1].mean():+.4f}）", flush=True)
d = sc["學的權重＋3 種子"] - sc["F：分三組＋3 種子"]
print(f"學的權重 vs F（同樣 3 種子）：{d.mean():+.4f} ± {per_player_se(d, pqt):.4f}（保留 {d[src == 0].mean():+.4f}、驗證 {d[src == 1].mean():+.4f}）")
np.savez(f"{S}/cpu18/lab11.npz", src=src, players=pqt, **{k: v for k, v in sc.items()})
