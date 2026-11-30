"""11/18 晚：F（分三組）和 L（學的每一手權重）兩份預測平均，會不會比單獨一份好？（只用 CPU；同折同題配對比較）
整條流程都在折內學；L 每一折用那一折自己學的 likw。平均方式：每題 10 級的 log 機率先各自正規化，再取平均（等於機率的幾何平均）。"""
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
cfg = {"F": dict(likc_bins=True, learned=False), "L": dict(likc_bins=False, learned=True)}
mems = {k: load_members(ev, **v) for k, v in cfg.items()}
pool = mems["F"][1]
qt, labt, pqt, f = cv_folds(pool, 5)
pf = np.array([f[int(p)] for p in pqt])
allp = np.unique(pool["player"])
src = np.array([pool["src"][q[0]] for q in qt])
P = {k: np.zeros((len(qt), 10)) for k in cfg}
for k in range(5):
    te = np.nonzero(pf == k)[0]
    trp = np.array([p for p in allp if f.get(int(p), -1) != k])
    qk = [qt[i] for i in te]
    for name in cfg:
        mem = [dict(m, Fp=m["Fp_fold"][k]) if "Fp_fold" in m else m for m in mems[name][0]]
        ws, mm, th = fit_recipe(mem, pool, trp, (1, 11, 21))
        P[name][te] = predict(mem, ws, mm, th, [m["Fp"] for m in mem], [m["Gp"] for m in mem], pool["hd"], qk)
    print(f"折 {k} [{time.time() - t0:.0f}s]", flush=True)


def norm(L):
    L = L - L.max(1, keepdims=True)
    return L - np.log(np.exp(L).sum(1, keepdims=True))


sc = {"F": score(P["F"], labt), "L": score(P["L"], labt)}
for a in (0.3, 0.5, 0.7):
    sc[f"平均（F 佔 {a}）"] = score(a * norm(P["F"]) + (1 - a) * norm(P["L"]), labt)
base = sc["L"]
for name, s in sc.items():
    d = s - base
    print(f"{name:14s} {s.mean():.4f}  對 L {d.mean():+.4f} ± {per_player_se(d, pqt):.4f}"
          f"（保留 {d[src == 0].mean():+.4f}、驗證 {d[src == 1].mean():+.4f}）", flush=True)
np.savez(f"{S}/cpu18/lab13.npz", F=P["F"], L=P["L"], labt=labt, pqt=pqt, src=src)
