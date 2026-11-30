"""lab16b（看過 lab16 之後補的探索，有事後挑選的成分）：k07 在合併裡佔一半（四個 KataGo 家族主幹幾乎一樣，等權平均時 k07 只佔 1/5）、只用 k07。
原本的說明：11/19：k07（等級從 KataGo 對局資訊入口進去，notebook 28.2）加進目前交的 L，有沒有進步？（只用 CPU；合併 5 折、同折同題配對）
四個 KataGo 主幹用 L 的做法（學的每一手權重，每一折用那一折自己學的 likw），k07 先用原本的 likc（還沒有 likw）；
每個主幹自己的每盤合併權重（meta_tied_choice.json）照舊，階層模型與平移整條在折內學。
  python3 docs/breakthrough/cpu16/lab16.py FIT CHOICE VAL PUB PRIV   ← 新主幹的五個檔（和 --evidence 同順序）"""
import json
import sys
import time

import numpy as np

sys.path.insert(0, ".")
from src.meta_matchmaking import load_evidence  # noqa: E402
from src.meta_pool import cv_folds, fit_recipe, load_members, predict  # noqa: E402
from src.meta_tied import per_player_se, same_games, score  # noqa: E402

S = "scratch"
NEW = sys.argv[1:6]
rec = json.load(open(f"{S}/rel16b/mm/mm_choice.json"))
ev4 = load_evidence([tuple(e) for e in rec["evidence"]])
ev7 = load_evidence([tuple(NEW)])
t0 = time.time()
memL, pool = load_members(ev4, likc_bins=False, learned=True)
memA, poolA = load_members(ev4, likc_bins=False, learned=False)
mem7, pool7 = load_members(ev7, likc_bins=False, learned=False)
for t in ("fit", "val"):
    same_games(memL[0]["z"][t], mem7[0]["z"][t], f"新主幹的 {t} 特徵")
for t in ("pub", "priv"):
    assert np.array_equal(memL[0]["z"][t]["player"], mem7[0]["z"][t]["player"])
    assert np.array_equal(memL[0]["z"][t]["set_keys"], mem7[0]["z"][t]["set_keys"])
print(f"讀檔 {time.time() - t0:.0f}s；新主幹挑到的證據 {list(json.load(open(NEW[1]))['best']['weights'])}", flush=True)
cfg = {"L（目前交的）": (memL, (1, 11, 21)),
       "L＋k07（佔一半）": (memL + mem7 * 4, (1, 11, 21)),
       "A＋k07（佔一半）": (memA + mem7 * 4, (1, 11, 21)),
       "只用 k07": (mem7, (1, 11, 21))}
qt, labt, pqt, f = cv_folds(pool, 5)
pf = np.array([f[int(p)] for p in pqt])
allp = np.unique(pool["player"])
src = np.array([pool["src"][q[0]] for q in qt])
sc = {k: np.zeros(len(qt)) for k in cfg}
for k in range(5):
    te = np.nonzero(pf == k)[0]
    trp = np.array([p for p in allp if f.get(int(p), -1) != k])
    qk = [qt[i] for i in te]
    for name, (mems, seeds) in cfg.items():
        mem = [dict(m, Fp=m["Fp_fold"][k]) if "Fp_fold" in m else m for m in mems]
        ws, mm, th = fit_recipe(mem, pool, trp, seeds)
        sc[name][te] = score(predict(mem, ws, mm, th, [m["Fp"] for m in mem], [m["Gp"] for m in mem], pool["hd"], qk), labt[te])
    print(f"折 {k}：" + "  ".join(f"{n} {sc[n][te].mean():.4f}" for n in cfg) + f"  [{time.time() - t0:.0f}s]", flush=True)
for a in ("L＋k07（佔一半）", "A＋k07（佔一半）", "只用 k07"):
    b = "L（目前交的）"
    d = sc[a] - sc[b]
    print(f"{a} − {b}：{sc[a].mean():.4f} vs {sc[b].mean():.4f} → {d.mean():+.4f} ± {per_player_se(d, pqt):.4f}"
          f"（保留 {d[src == 0].mean():+.4f}、驗證 {d[src == 1].mean():+.4f}）", flush=True)
np.savez(f"{S}/cpu18/lab16b.npz", src=src, players=pqt, **{k: v for k, v in sc.items()})
