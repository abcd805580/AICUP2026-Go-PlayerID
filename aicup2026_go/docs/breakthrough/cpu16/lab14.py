"""11/18 晚：主幹變強，「玩家層級的固定偏差」會不會跟著變小？（只用 CPU、驗證玩家 198 位）
同一套題目層級的合併（lp、likc、top1、ent，目標＋對手，按玩家 5 折在折內學權重），換不同強度的主幹：
從頭練的 r06、r10 → KataGo 微調的 k02、k03、k04、k06 → 四個平均。
看：分數、期望等級殘差的「玩家平均」標準差（固定偏差）與「同一位玩家各題之間」的標準差（抽樣雜訊），以及不同主幹的玩家偏差相關多少。
如果主幹變強只讓抽樣雜訊變小、固定偏差幾乎不動，再換更強的主幹也不會大幅提升。"""
import sys

import numpy as np

sys.path.insert(0, ".")
from src.meta_tied import fit_weights, predict, score  # noqa: E402
from src.rank_metric import make_questions  # noqa: E402

S = "scratch"
M = {"r06（從頭練）": f"{S}/r10/feats_val__r06_policy_ch192_b10_k8_sym8_180k.npz",
     "r10（從頭練、較大）": f"{S}/r10/feats_val__r10_policy_ch256_b12_k8_sym8_240k.npz",
     "k02": f"{S}/k02/feats_val__k02_kata_b18_ft_ho80.npz",
     "k03": f"{S}/k03/feats_val__k03_kata_b18_ft2_ho80.npz",
     "k04": f"{S}/k04/feats_val__k04_kata_b18_ft_s2_ho80.npz",
     "k06": f"{S}/k06/feats_val__k06_kata_b18_both_ho80.npz"}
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
z0 = zs["k02"]
for k, z in zs.items():
    for key in ("games", "y", "player"):
        assert np.array_equal(z[key], z0[key]), (k, key)
Fs = {k: chans(z) for k, z in zs.items()}
Fs["k 四個平均"] = np.mean([Fs[k] for k in ("k02", "k03", "k04", "k06")], 0)
qs, lab, pl = make_questions(z0["player"], z0["y"], per_player=80, seed=2)
lab, pl = np.asarray(lab), np.asarray(pl)
n = np.array([len(q) for q in qs], np.float64)
up = np.unique(pl)
rng = np.random.default_rng(0)
fold = dict(zip(rng.permutation(up).tolist(), np.arange(len(up)) % 5))
pf = np.array([fold[int(p)] for p in pl])
idx = {p: np.nonzero(pl == p)[0] for p in up}
res = {}
print(f"驗證玩家 {len(up)} 位、{len(qs)} 題")
print(f"{'主幹':14s} 分數    固定偏差(級) 扣掉各級平均後 抽樣雜訊(級) 對數損失")
for name, F in Fs.items():
    Fq = np.stack([F[q].mean(0) for q in qs])
    use = list(range(F.shape[2]))
    L = np.zeros((len(qs), 10))
    for k in range(5):
        tr, te = pf != k, pf == k
        w = fit_weights(Fq[tr], lab[tr], n[tr], use, 0.25, 1e-3)
        L[te] = predict(Fq[te], n[te], use, w, 0.25)
    P = np.exp(L - L.max(1, keepdims=True))
    P /= P.sum(1, keepdims=True)
    er = P @ np.arange(10) - lab
    pm = np.array([er[idx[p]].mean() for p in up])
    plab = np.array([lab[idx[p][0]] for p in up])
    cm = np.array([pm[plab == c].mean() for c in range(10)])
    pmc = pm - cm[plab]                       # 扣掉「這個等級的玩家平均被高估／低估多少」（往中間縮），剩下「這個人和同等級的人不一樣」
    within = np.sqrt(np.mean([er[idx[p]].var() for p in up]))
    nll = -np.log(P[np.arange(len(lab)), lab]).mean()
    res[name] = pmc
    print(f"{name:14s} {score(L, lab).mean():.4f}  {pm.std():.3f}        {pmc.std():.3f}          {within:.3f}        {nll:.4f}", flush=True)
names = list(res)
print("\n玩家偏差（扣掉各級平均後）的相關：")
for a in names:
    print(f"  {a:14s} " + " ".join(f"{np.corrcoef(res[a], res[b])[0, 1]:.2f}" for b in names))
np.savez(f"{S}/cpu18/lab14.npz", **{f"pm_{i}": res[k] for i, k in enumerate(names)}, names=np.array(names))
