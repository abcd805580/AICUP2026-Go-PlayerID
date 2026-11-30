"""研究（11/20 傍晚）：PM3 的權重 8 是上次挑選範圍（1～8）的最大值，往上再找。（Colab CPU，約 1 分鐘）

事先定好（看結果之前）：
  * 基準 = v2026-11-20：F + 10·SK + E + C(r05) + 2·SET(r05) + 2·DISC(r05) + 8·PM3。
  * 主要 A：只動 PM3 的權重，w ∈ WS 只用原本 4 池挑（三池挑、第四池計分 = 誠實估計；四池挑出固定 w）；
    w ≠ 8 時，全新 8 池逐題配對對基準 > 2 個標準誤才換。
  * 參考 B：SK、SET、DISC、PM3 四個權重在原本 4 池上輪流調（每個權重在自己的格子裡挑，三輪），
    報告全新 8 池；B 要換，必須對基準和對 A 都 > 2 個標準誤。
用法：python comb_pm3w.py <PROJ>
"""
import json
import sys

import numpy as np

PROJ = sys.argv[1]
K = f"{PROJ}/task1_kprof"
KE = f"{PROJ}/task1_embset"
POOLS = {"orig": f"{K}/probe_pools.json", "n91": f"{KE}/newpools_pools.json", "n92": f"{K}/newpools2_pools.json"}
WS = (6, 8, 10, 12, 16, 20, 24, 32)
GRID = {"SK": (6, 8, 10, 12, 14), "SET": (1, 1.5, 2, 3, 4), "DISC": (1, 1.5, 2, 3, 4), "PM3": WS}
BASE_W = {"SK": 10.0, "SET": 2.0, "DISC": 2.0, "PM3": 8.0}


def base_mats(tag, i):
    if tag == "orig":
        z = np.load(f"{K}/disc3_mats_p{i}.npz")
        return {k[:-1]: z[k].astype(np.float64) for k in z.files}
    pre = f"{KE}/n91_mats_p{i}" if tag == "n91" else f"{K}/base_mats_p{i}"
    d = {}
    for part in ("a", "b"):
        z = np.load(f"{pre}_{part}.npz")
        d.update({k[:-1]: z[k].astype(np.float64) for k in z.files})
    return d


def score(S, t):
    r = (S > S[np.arange(len(t)), t][:, None]).sum(1) + 1
    return np.where(r <= 5, np.exp(-(r - 1.0)), 0.0)


def ms(x):
    se = x.std() / np.sqrt(x.size)
    return f"{x.mean():+.4f} ± {se:.4f}（{x.mean() / se if se > 0 else 0:.1f} 個標準誤）"


T, M = [], []
for tag in ("orig", "n91", "n92"):
    pools = json.load(open(POOLS[tag]))
    for i in range(4):
        T.append(np.array(pools[i]["q_true"]))
        d = base_mats(tag, i)
        a = np.load(f"{KE}/eval_cnn5/{tag}{i}.npz")
        M.append({"F": d["F"], "SK": d["SK"], "E": d["E"], "C": a["Cp"].astype(np.float64),
                  "SET": a["SETp"].astype(np.float64), "DISC": a["DISCp"].astype(np.float64),
                  "PM3": np.load(f"{PROJ}/task1_kpers/pm3/{tag}{i}.npz")["PM3"].astype(np.float64)})


def fuse(j, w):
    m = M[j]
    return m["F"] + w["SK"] * m["SK"] + m["E"] + m["C"] + w["SET"] * m["SET"] + w["DISC"] * m["DISC"] + w["PM3"] * m["PM3"]


def sc(j, w):
    return score(fuse(j, w), T[j])


def mean_on(idx, w):
    return float(np.mean([sc(j, w).mean() for j in idx]))


def report(nm, w, ref):
    d = [sc(j, w) - ref[j] for j in range(12)]
    print(f"{nm}：原本 4 池 {ms(np.concatenate(d[:4]))}；全新 8 池（主要）{ms(np.concatenate(d[4:]))}；12 池 {ms(np.concatenate(d))}；"
          "各池 " + " ".join(f"{x.mean():+.4f}" for x in d), flush=True)
    return d


base = [sc(j, BASE_W) for j in range(12)]
print(f"v2026-11-20（8·PM3）：原本 4 池 {np.mean([b.mean() for b in base[:4]]):.4f}、全新 8 池 {np.mean([b.mean() for b in base[4:]]):.4f}", flush=True)
print("PM3 權重（原本 4 池平均 | 全新 8 池平均，只供參考）：" + "、".join(
    f"{w}: {mean_on(range(4), dict(BASE_W, PM3=w)):.4f} | {mean_on(range(4, 12), dict(BASE_W, PM3=w)):.4f}" for w in WS), flush=True)

# 主要 A
Sc = np.array([[sc(j, dict(BASE_W, PM3=w)).mean() for j in range(4)] for w in WS])
hon = []
for h in range(4):
    w = WS[int(np.argmax(Sc[:, [x for x in range(4) if x != h]].mean(1)))]
    hon.append(sc(h, dict(BASE_W, PM3=w)) - base[h])
wA = WS[int(np.argmax(Sc.mean(1)))]
print(f"主要 A：原本 4 池誠實 {ms(np.concatenate(hon))}；四池挑 w={wA}", flush=True)
A = dict(BASE_W, PM3=wA)
dA = report(f"  A（{wA}·PM3）對 v2026-11-20", A, base)

# 參考 B：四個權重在原本 4 池上輪流調
B = dict(BASE_W)
for rnd in range(3):
    for k in ("PM3", "SK", "SET", "DISC"):
        best = max(GRID[k], key=lambda v: mean_on(range(4), dict(B, **{k: v})))
        B[k] = float(best)
print(f"參考 B：原本 4 池輪流調 → {B}", flush=True)
report("  B 對 v2026-11-20", B, base)
report("  B 對 A", B, [sc(j, A) for j in range(12)])
