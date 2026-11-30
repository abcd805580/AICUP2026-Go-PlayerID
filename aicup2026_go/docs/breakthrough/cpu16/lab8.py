"""11/18 實驗 4：k02 驗證玩家 4 向 vs 8 向對稱（notebook 25.1 後半：另一半 4 種轉法再合併）。

(a) 每盤：k02 每盤證據（A 的每盤合併權重）只看一盤的計分、對數損失。
(b) A 原樣（參數、平移都不重學）只把 k02 的驗證特徵換成 8 向，在同一批驗證題目上配對比較（k02 只佔四個主幹平均的 1/4）。
(c) 只用 k02：A 的配方在 k02 保留玩家（4 向）上學，再套到驗證玩家 4 向 / 8 向。
"""
import json
import sys

import numpy as np

sys.path.insert(0, ".")
from src.meta_matchmaking import (K, evidence, fit_model, load_evidence, logits, mm_apply, model_from_params,  # noqa: E402
                                  pack, per_game)
from src.meta_shift import SCALARS, question_scalars, shift_bases  # noqa: E402
from src.meta_strength import fit_theta  # noqa: E402
from src.meta_tied import per_player_se, score  # noqa: E402
from src.rank_metric import make_questions  # noqa: E402

S = "scratch"
N2 = "k02_kata_b18_ft_ho80"
rec = json.load(open(f"{S}/rel16b/mm/mm_choice.json"))
USE = list(range(len(SCALARS)))

z4 = np.load(f"{S}/k02/feats_val__{N2}.npz")
z8 = np.load(f"{S}/k02/feats_val_s8__{N2}.npz")
assert np.array_equal(z4["games"], z8["games"]) and np.array_equal(z4["y"], z8["y"])
ch = json.load(open(f"{S}/k02/mk/meta_tied_choice.json"))
y = z4["y"].astype(int)

print("== (a) 每盤 ==")
for nm, z in (("4 向", z4), ("8 向", z8)):
    T, O, _ = per_game(z, ch)
    for what, L in (("目標 lp 平均", z["lp_target"].astype(np.float64)), ("A 的每盤證據 T+O", T + O)):
        Lc = L - L.max(1, keepdims=True)
        lp = Lc - np.log(np.exp(Lc).sum(1, keepdims=True))
        print(f"  {nm} {what:14s}：一盤計分 {score(L, y).mean():.4f}  對數損失 {-lp[np.arange(len(y)), y].mean():.4f}")
print(f"  每盤特徵差異：lp_target 平均絕對差 {np.abs(z4['lp_target'] - z8['lp_target']).mean():.4f}")

print("== (b) A 原樣，只換 k02 的驗證特徵 ==")
ev = load_evidence([tuple(e) for e in rec["evidence"]])
ev8 = [(c, dict(p)) for c, p in ev]
ev8[0][1]["val"] = f"{S}/k02/feats_val_s8__{N2}.npz"
qv, labv, pqv = make_questions(z4["player"], y, 80, "test", seed=int(z4["seed"]) + 1009)
m = model_from_params(rec["params"])
w = np.asarray(rec["shift"]["w"], float)
s4 = score(mm_apply(m, ev, "val", qv, USE, w), labv)
s8 = score(mm_apply(m, ev8, "val", qv, USE, w), labv)
print(f"  A 原樣 {s4.mean():.4f}（應為 0.7297）→ k02 換 8 向 {s8.mean():.4f}：{s8.mean() - s4.mean():+.4f} ± {per_player_se(s8 - s4, pqv):.4f}")

print("== (c) 只用 k02：A 的配方在 k02 保留玩家上學 ==")
ev2 = [ev[0]]
Tf, Of, hdf, zfs = evidence(ev2, "fit")
qf, labf, _ = make_questions(zfs[0]["player"], zfs[0]["y"].astype(int), 40, "test", seed=1)
nf = np.array([len(q) for q in qf], float)
df = pack(Tf, Of, hdf, qf)
mk = fit_model(df, labf, robust=True)
th = fit_theta(logits(mk, df), shift_bases(question_scalars(zfs, qf), USE), nf, labf, 0.0, 0.01)
ev2_8 = [(ev2[0][0], dict(ev2[0][1], val=f"{S}/k02/feats_val_s8__{N2}.npz"))]
c4 = score(mm_apply(mk, ev2, "val", qv, USE, th), labv)
c8 = score(mm_apply(mk, ev2_8, "val", qv, USE, th), labv)
print(f"  k02 單獨：4 向 {c4.mean():.4f} → 8 向 {c8.mean():.4f}：{c8.mean() - c4.mean():+.4f} ± {per_player_se(c8 - c4, pqv):.4f}")
