"""11/19：測試題的等級比例（label shift）校正——用 L 的機率重做（11/16 用舊模型試過：不穩、不做）。只用 CPU。
(1) L 在全部玩家上學一次，預測兩份測試題（和 v2026-11-18c 交的同一份），用 EM（Saerens 2002）與 BBSE（混淆矩陣法）估各等級比例。
(2) 模擬：從合併 5 折的折內預測（lab12.npz，L 的配方）抽 400 題組成「假測試題」，真實比例分別設成：一樣多、像 public 估的、像 private 估的、
    比估的更偏、反方向偏；每組抽 300 次，估比例 → 部分校正（log 先驗加 λ·log(π̂/π0)），看分數變化。
(3) 實際測試題：各種 λ 會改幾題。"""
import json
import sys
import time

import numpy as np

sys.path.insert(0, ".")
from src.meta_blend import test_questions  # noqa: E402
from src.meta_matchmaking import load_evidence  # noqa: E402
from src.meta_pool import fit_recipe, hd_of, load_members, predict  # noqa: E402
from src.meta_tied import score  # noqa: E402
from src.rank_metric import LEVEL_ORDER  # noqa: E402

S = "scratch"
K = 10
LAMS = (0.0, 0.25, 0.5, 0.75, 1.0)


def norm(L):
    L = L - L.max(1, keepdims=True)
    return L - np.log(np.exp(L).sum(1, keepdims=True))


def em_prior(LP, pi0, iters=200):
    P = np.exp(LP)
    pi = pi0.copy()
    for _ in range(iters):
        Q = P * (pi / pi0)
        Q /= Q.sum(1, keepdims=True)
        pi = Q.mean(0)
    return pi


def bbse_prior(LP, C, pi0):
    """C[i, j] = 標籤 j 的題目平均預測機率 i（合併 5 折）；解 C w = μ（w = π/π0 的比例），投影到非負、和為 1。"""
    mu = np.exp(LP).mean(0)
    w, *_ = np.linalg.lstsq(C, mu, rcond=None)
    pi = np.clip(w, 1e-4, None)
    return pi / pi.sum()


def adapt(LP, pi, pi0, lam):
    return norm(LP + lam * np.log(pi / pi0))


t0 = time.time()
z = np.load(f"{S}/cpu18/lab12.npz")
Lt, labt, pqt = norm(z["Lt"]), z["labt"], z["pqt"]
pi0 = np.bincount(labt, minlength=K) / len(labt)
C = np.stack([np.exp(Lt[labt == j]).mean(0) for j in range(K)], 1)
print("合併 5 折的類別比例 π0：", np.round(pi0, 3))

rec = json.load(open(f"{S}/rel16b/mm/mm_choice.json"))
ev = load_evidence([tuple(e) for e in rec["evidence"]])
mem, pool = load_members(ev, likc_bins=False, learned=True)
ws, mm, th = fit_recipe(mem, pool, None, (1, 11, 21))
LT = {}
for t in ("pub", "priv"):
    zt = mem[0]["z"][t]
    qs, keys = test_questions(zt)
    LT[t] = norm(predict(mem, ws, mm, th, [m["F"][t] for m in mem], [m["G"][t] for m in mem], hd_of(zt), qs))
sub = {}
import csv  # noqa: E402
for row in csv.DictReader(open(f"{S}/x18/learned/sub.csv", encoding="utf-8")):
    sub[row["question_id"]] = row["pred_rank"]
from src.meta_matchmaking import decide  # noqa: E402
lv = {x: i for i, x in enumerate(LEVEL_ORDER)}
dd = np.concatenate([decide(LT["pub"]), decide(LT["priv"])])
ref = np.array([lv[v] for v in sub.values()])
print(f"[{time.time() - t0:.0f}s] 重算的 L 答案和交的 sub.csv 相同：{np.array_equal(dd, ref)}（{(dd == ref).mean():.4f}）")

PI = {}
for t in ("pub", "priv"):
    PI[t + "_em"] = em_prior(LT[t], pi0)
    PI[t + "_bbse"] = bbse_prior(LT[t], C, pi0)
    pred = np.exp(LT[t]).mean(0)
    print(f"{t}：預測機率平均 {np.round(pred, 3)}")
    print(f"     EM 估 {np.round(PI[t + '_em'], 3)}")
    print(f"     BBSE 估 {np.round(PI[t + '_bbse'], 3)}")
both = np.concatenate([LT["pub"], LT["priv"]])
PI["both_em"] = em_prior(both, pi0)
print("兩份合起來 EM 估：", np.round(PI["both_em"], 3), " 期望等級", round(float(PI["both_em"] @ np.arange(K)), 2), "（一樣多 4.5）")

# ---- 模擬
rng = np.random.default_rng(0)
up = np.unique(pqt)
plab = {int(p): int(labt[np.nonzero(pqt == p)[0][0]]) for p in up}
byc = {c: [p for p in up if plab[int(p)] == c] for c in range(K)}
qi = {int(p): np.nonzero(pqt == p)[0] for p in up}
ref_pi = PI["both_em"]
scen = {"一樣多": pi0,
        "像兩份估的": ref_pi,
        "比估的更偏（2 倍）": (lambda q: q / q.sum())(pi0 * (ref_pi / pi0) ** 2),
        "反方向偏": (lambda q: q / q.sum())(pi0 * (ref_pi / pi0)[::-1])}
NS = 300
print("\n模擬（每組 300 次、每次 400 題、每位玩家最多 1 題）：λ = " + " / ".join(map(str, LAMS)))
for est in ("em", "bbse"):
    for name, pis in scen.items():
        gains = np.zeros((NS, len(LAMS)))
        for s in range(NS):
            cls = rng.choice(K, 400, p=pis)
            idx = []
            for c in range(K):
                n = int((cls == c).sum())
                ps = rng.choice(byc[c], n, replace=n > len(byc[c]))
                idx += [rng.choice(qi[int(p)]) for p in ps]
            idx = np.array(idx)
            LP, y = Lt[idx], labt[idx]
            pih = em_prior(LP, pi0) if est == "em" else bbse_prior(LP, C, pi0)
            s0 = score(LP, y).mean()
            gains[s] = [score(adapt(LP, pih, pi0, lam), y).mean() - s0 for lam in LAMS]
        m, sd = gains.mean(0), gains.std(0)
        print(f"  {est:4s} 真實比例 {name:10s}：" + "  ".join(f"{a:+.4f}" for a in m) +
              f"   （λ=0.5 時 5% 最差 {np.percentile(gains[:, 2], 5):+.4f}）", flush=True)

print("\n實際測試題，各種 λ 會改幾題（EM，兩份分開估）：")
for lam in LAMS[1:]:
    ch = 0
    for t in ("pub", "priv"):
        d0 = decide(LT[t])
        d1 = decide(adapt(LT[t], PI[t + "_em"], pi0, lam))
        ch += int((d0 != d1).sum())
    print(f"  λ={lam}：改 {ch} / 800 題")
np.savez(f"{S}/cpu19/lab18.npz", Lpub=LT["pub"], Lpriv=LT["priv"], **{k: v for k, v in PI.items()}, pi0=pi0, C=C)
