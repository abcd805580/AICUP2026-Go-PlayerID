"""11/19：「這題各盤之間有多一致」當新證據（只用 CPU；L 的配方、合併 5 折、同折同題配對）。
每盤的目標／對手證據（四個主幹、每盤權重合併後的 T、O）各換算成一個期望等級；每題算各盤之間的標準差（D_t、D_o，在訓練題上標準化）。
加進最後一層（平移／校準，fit_theta，凸、在折內學）的三種方式：
  平移：D × (k − 4.5)（不一致的人整體偏強或偏弱）
  溫度：D × (L − L 的平均)（不一致的題目，機率該更平或更尖）
  兩者都加"""
import json
import sys
import time

import numpy as np

sys.path.insert(0, ".")
from src.meta_matchmaking import fit_model, load_evidence, logits, pack  # noqa: E402
from src.meta_pool import USE, cv_folds, load_members, per_game_TO, qscalars, questions  # noqa: E402
from src.meta_shift import shift_bases  # noqa: E402
from src.meta_strength import apply, fit_theta  # noqa: E402
from src.meta_tied import fit_weights, per_player_se, question_tensor, score  # noqa: E402

S = "scratch"
K = 10
CTR = np.arange(K) - 4.5


def disp(T, O, qs):
    def lev(E):
        p = np.exp(E - E.max(1, keepdims=True))
        return (p / p.sum(1, keepdims=True)) @ np.arange(K)
    lt, lo = lev(T), lev(O)
    return np.stack([[lt[q].std(), lo[q].std()] for q in qs])


def bases(L, B0, D, mode):
    if mode == "none":
        return B0
    Lc = L - L.mean(1, keepdims=True)
    extra = []
    if mode in ("shift", "both"):
        extra.append(D[:, None, :] * CTR[None, :, None])
    if mode in ("temp", "both"):
        extra.append(D[:, None, :] * Lc[:, :, None])
    return np.concatenate([B0] + extra, 2)


def fit(mem, pool, players, seeds, mode):
    qs, lab = [], []
    for sd in seeds:
        q, l, _ = questions(pool, 40, sd, players)
        qs += q
        lab.append(l)
    lab = np.concatenate(lab)
    n = np.array([len(q) for q in qs], float)
    ws = [fit_weights(question_tensor(m["Fp"], qs), lab, n, m["use"], m["beta"], 0.001) for m in mem]
    T, O = per_game_TO([m["Fp"] for m in mem], mem, ws)
    d = pack(T, O, pool["hd"], qs)
    mm = fit_model(d, lab, robust=True)
    L = logits(mm, d)
    D = disp(T, O, qs)
    mu, sd = D.mean(0), D.std(0) + 1e-9
    B = bases(L, shift_bases(qscalars([m["Gp"] for m in mem], qs), USE), (D - mu) / sd, mode)
    th = fit_theta(L, B, n, lab, 0.0, 0.01)
    return ws, mm, th, (mu, sd)


def pred(mem, ws, mm, th, norm_, qs, mode):
    T, O = per_game_TO([m["Fp"] for m in mem], mem, ws)
    d = pack(T, O, POOL["hd"], qs)
    L = logits(mm, d)
    D = (disp(T, O, qs) - norm_[0]) / norm_[1]
    n = np.array([len(q) for q in qs], float)
    return apply(L, bases(L, shift_bases(qscalars([m["Gp"] for m in mem], qs), USE), D, mode), n, 0.0, th)


rec = json.load(open(f"{S}/rel16b/mm/mm_choice.json"))
ev = load_evidence([tuple(e) for e in rec["evidence"]])
t0 = time.time()
MEM, POOL = load_members(ev, likc_bins=False, learned=True)
qt, labt, pqt, f = cv_folds(POOL, 5)
pf = np.array([f[int(p)] for p in pqt])
allp = np.unique(POOL["player"])
src = np.array([POOL["src"][q[0]] for q in qt])
nq = np.array([len(q) for q in qt])
MODES = ("none", "shift", "temp", "both")
sc = {m: np.zeros(len(qt)) for m in MODES}
for k in range(5):
    te = np.nonzero(pf == k)[0]
    trp = np.array([p for p in allp if f.get(int(p), -1) != k])
    mem = [dict(m, Fp=m["Fp_fold"][k]) for m in MEM]
    for mode in MODES:
        ws, mm, th, nz = fit(mem, POOL, trp, (1, 11, 21), mode)
        sc[mode][te] = score(pred(mem, ws, mm, th, nz, [qt[i] for i in te], mode), labt[te])
    print(f"折 {k}：" + "  ".join(f"{m} {sc[m][te].mean():.4f}" for m in MODES) + f"  [{time.time() - t0:.0f}s]", flush=True)
names = {"none": "L（目前交的）", "shift": "＋一致性（平移）", "temp": "＋一致性（溫度）", "both": "＋一致性（兩者）"}
for m in MODES[1:]:
    d = sc[m] - sc["none"]
    by = "  ".join(f"{g} 盤 {d[nq == g].mean():+.4f}" for g in (5, 10, 15, 20))
    print(f"{names[m]} − L：{sc[m].mean():.4f} vs {sc['none'].mean():.4f} → {d.mean():+.4f} ± {per_player_se(d, pqt):.4f}"
          f"（保留 {d[src == 0].mean():+.4f}、驗證 {d[src == 1].mean():+.4f}）｜{by}", flush=True)
np.savez(f"{S}/cpu19/lab19.npz", src=src, players=pqt, **sc)
