"""lab18 的補充：等級比例只用「一個參數的傾斜」π_γ(k) ∝ π0(k)·exp(γ·(k − 4.5))（往級位或段位整體偏），估計雜訊小很多。
γ 用測試題預測的邊際似然最大化估（只有一個數），再用 λ 部分校正。模擬同 lab18（每組 300 次、400 題）。"""
import sys

import numpy as np
from scipy.optimize import minimize_scalar

sys.path.insert(0, ".")
from src.meta_matchmaking import decide  # noqa: E402
from src.meta_tied import score  # noqa: E402

S = "scratch"
K = 10
KK = np.arange(K) - 4.5
LAMS = (0.0, 0.5, 1.0)


def norm(L):
    L = L - L.max(1, keepdims=True)
    return L - np.log(np.exp(L).sum(1, keepdims=True))


def tilt(g, pi0):
    q = pi0 * np.exp(g * KK)
    return q / q.sum()


def est_gamma(LP, pi0):
    P = np.exp(LP)
    f = lambda g: -np.log((P * (tilt(g, pi0) / pi0)).sum(1)).sum()
    return minimize_scalar(f, bounds=(-1.5, 1.5), method="bounded").x


z = np.load(f"{S}/cpu18/lab12.npz")
Lt, labt, pqt = norm(z["Lt"]), z["labt"], z["pqt"]
pi0 = np.bincount(labt, minlength=K) / len(labt)
zt = np.load(f"{S}/cpu19/lab18.npz")
G = {t: est_gamma(zt[f"L{t}"], pi0) for t in ("pub", "priv")}
gb = est_gamma(np.concatenate([zt["Lpub"], zt["Lpriv"]]), pi0)
print(f"γ 估計：public {G['pub']:+.3f}、private {G['priv']:+.3f}、兩份合起來 {gb:+.3f}（負 = 偏級位）；對應期望等級 {tilt(gb, pi0) @ np.arange(K):.2f}（一樣多 4.5）")
# 用 bootstrap 看 γ 的不確定性
rng = np.random.default_rng(1)
both = np.concatenate([zt["Lpub"], zt["Lpriv"]])
bs = [est_gamma(both[rng.integers(0, len(both), len(both))], pi0) for _ in range(200)]
print(f"γ 的 bootstrap 95% 區間：[{np.percentile(bs, 2.5):+.3f}, {np.percentile(bs, 97.5):+.3f}]")
up = np.unique(pqt)
plab = {int(p): int(labt[np.nonzero(pqt == p)[0][0]]) for p in up}
byc = {c: [p for p in up if plab[int(p)] == c] for c in range(K)}
qi = {int(p): np.nonzero(pqt == p)[0] for p in up}
print("\n模擬（γ 估計、λ = " + " / ".join(map(str, LAMS)) + "）")
for name, g in (("一樣多（γ=0）", 0.0), ("像估的", gb), ("比估的更偏（2 倍）", 2 * gb), ("反方向", -gb)):
    pis = tilt(g, pi0)
    gains, ghat = np.zeros((300, len(LAMS))), []
    for s in range(300):
        cls = rng.choice(K, 400, p=pis)
        idx = []
        for c in range(K):
            n = int((cls == c).sum())
            ps = rng.choice(byc[c], n, replace=n > len(byc[c]))
            idx += [rng.choice(qi[int(p)]) for p in ps]
        idx = np.array(idx)
        LP, y = Lt[idx], labt[idx]
        gh = est_gamma(LP, pi0)
        ghat.append(gh)
        s0 = score(LP, y).mean()
        gains[s] = [score(norm(LP + lam * gh * KK), y).mean() - s0 for lam in LAMS]
    print(f"  真實 {name:14s}（γ={g:+.3f}）：估到 γ 平均 {np.mean(ghat):+.3f}±{np.std(ghat):.3f}；分數變化 " +
          "  ".join(f"{a:+.4f}" for a in gains.mean(0)) + f"   （λ=1 時 5% 最差 {np.percentile(gains[:, 2], 5):+.4f}）", flush=True)
ch = sum(int((decide(zt[f"L{t}"]) != decide(norm(zt[f"L{t}"] + G[t] * KK))).sum()) for t in ("pub", "priv"))
chb = sum(int((decide(zt[f"L{t}"]) != decide(norm(zt[f"L{t}"] + gb * KK))).sum()) for t in ("pub", "priv"))
print(f"\n實際測試題（λ=1）：兩份各自估 γ 改 {ch} / 800 題；用合起來的 γ 改 {chb} / 800 題")
