"""11/19：k07 試跑（notebook 28.1）的判斷——門檻在 docs/kata_backbone/README.md 第 12 節（看結果之前定好）。
驗證玩家 197 位、和 lab14 同一套題目層級合併（lp、likc、top1、ent，目標＋對手，按玩家 5 折在折內學權重）。
k02 與 k07 都用 1 向對稱的特徵比（k02 另算的 val_s1）；k02 4 向只當參考。
  python3 docs/breakthrough/cpu16/lab15.py <k07a 的 feats_val> <k02 的 feats_val_s1>"""
import sys

import numpy as np

sys.path.insert(0, ".")
from src.meta_tied import fit_weights, per_player_se, predict, score  # noqa: E402
from src.rank_metric import make_questions  # noqa: E402

S = "scratch"
F7, F2S1 = sys.argv[1], sys.argv[2]
M = {"k02（4 向，參考）": f"{S}/k02/feats_val__k02_kata_b18_ft_ho80.npz", "k02（1 向）": F2S1, "k07 試跑（1 向）": F7}
BASES = ("lp", "likc", "top1", "ent")


def chans(z):
    names = [str(n) for n in z["names"]]
    col = {n: i for i, n in enumerate(names)}
    X = z["X"].astype(np.float64)
    out = []
    for s in "to":
        for b in BASES:
            B = np.stack([X[:, col[f"{s}_{b}_{k}"]] for k in range(10)], 1)
            out.append(B - B.mean(1, keepdims=True))
    F = np.stack(out, 2)
    return F / F.reshape(-1, F.shape[2]).std(0)


zs = {k: np.load(v) for k, v in M.items()}
z0 = zs["k02（4 向，參考）"]
for k, z in zs.items():
    for key in ("games", "y", "player"):
        assert np.array_equal(z[key], z0[key]), (k, key)
Fs = {k: chans(z) for k, z in zs.items()}
qs, lab, pl = make_questions(z0["player"], z0["y"], per_player=80, seed=2)
lab, pl = np.asarray(lab), np.asarray(pl)
n = np.array([len(q) for q in qs], np.float64)
up = np.unique(pl)
rng = np.random.default_rng(0)
fold = dict(zip(rng.permutation(up).tolist(), np.arange(len(up)) % 5))
pf = np.array([fold[int(p)] for p in pl])
idx = {p: np.nonzero(pl == p)[0] for p in up}
plab = np.array([lab[idx[p][0]] for p in up])
SC, BIAS, EXP, LOG = {}, {}, {}, {}
print(f"驗證玩家 {len(up)} 位、{len(qs)} 題")
print(f"{'':28s} 分數    玩家偏差(扣各級平均) 各題之間 對數損失")
for name, F in Fs.items():
    Fq = np.stack([F[q].mean(0) for q in qs])
    use = list(range(F.shape[2]))
    L = np.zeros((len(qs), 10))
    for k in range(5):
        tr, te = pf != k, pf == k
        w = fit_weights(Fq[tr], lab[tr], n[tr], use, 0.25, 1e-3)
        L[te] = predict(Fq[te], n[te], use, w, 0.25)
    LOG[name] = L


def report(name, L):
    P = np.exp(L - L.max(1, keepdims=True))
    P /= P.sum(1, keepdims=True)
    ex = P @ np.arange(10)
    er = ex - lab
    pm = np.array([er[idx[p]].mean() for p in up])
    cm = np.array([pm[plab == c].mean() for c in range(10)])
    pmc = pm - cm[plab]
    within = np.sqrt(np.mean([er[idx[p]].var() for p in up]))
    nll = -np.log(P[np.arange(len(lab)), lab]).mean()
    SC[name], BIAS[name], EXP[name] = score(L, lab), pmc, ex
    print(f"{name:28s} {SC[name].mean():.4f}  {pmc.std():.3f}               {within:.3f}    {nll:.4f}", flush=True)


def norm(L):
    L = L - L.max(1, keepdims=True)
    return L - np.log(np.exp(L).sum(1, keepdims=True))


a, b, ab = "k02（1 向）", "k07 試跑（1 向）", "k02＋k07（各自學、log 機率平均）"
LOG[ab] = 0.5 * (norm(LOG[a]) + norm(LOG[b]))
for name, L in LOG.items():
    report(name, L)
d1 = SC[b] - SC[a]
d2 = SC[ab] - SC[a]
rb = np.corrcoef(BIAS[a], BIAS[b])[0, 1]
re = np.corrcoef(EXP[a], EXP[b])[0, 1]
print(f"\nk07 − k02：{d1.mean():+.4f} ± {per_player_se(d1, pl):.4f}")
print(f"k02＋k07 − k02：{d2.mean():+.4f} ± {per_player_se(d2, pl):.4f}")
print(f"玩家偏差相關 {rb:.3f}；每題期望等級相關 {re:.4f}")
g1 = d1.mean() >= -0.010
g2 = d2.mean() >= 0.003 or rb <= 0.97
print(f"門檻 1（k07 ≥ k02 − 0.010）：{'過' if g1 else '沒過'}；門檻 2（合起來 ≥ +0.003 或偏差相關 ≤ 0.97）：{'過' if g2 else '沒過'}"
      f" → {'建議做 28.2' if g1 and g2 else '不建議做 28.2'}")
