"""研究（11/20）：cnnid_r06（每盤 96 手）、PM3（選項特徵加認人主幹）對 v2026-11-19c 有沒有進步？（Colab CPU，幾秒）

事先定好（看結果之前）：
  * 基準 = v2026-11-19c：F + 10·SK + E + C(r05) + 2·SET(r05) + 2·DISC(r05) + 4·PM2。
  * 主要一（r06）：盤面／整組／判別三個都換成 r06（eval_cnn6），權重全部不動；全新 8 池逐題配對 > 2 個標準誤才採用。
  * 主要二（PM3）：4·PM2 換成 w·PM3，w 只用原本 4 池挑（WS 之中；三池挑、第四池計分 = 誠實估計），全新 8 池 > 2 個標準誤才採用。
  * 兩個都過：一起換（r06 ＋ w·PM3）再和基準比一次，報告用。
  * 參考：4·PM2＋w·PM3；只換盤面；各池單獨分數。
用法：python comb_r06.py <PROJ>（缺 eval_cnn6 或 pm3 就只做有的那一項）
"""
import json
import os
import sys

import numpy as np

PROJ = sys.argv[1]
K = f"{PROJ}/task1_kprof"
KE = f"{PROJ}/task1_embset"
POOLS = {"orig": f"{K}/probe_pools.json", "n91": f"{KE}/newpools_pools.json", "n92": f"{K}/newpools2_pools.json"}
WS = (1, 2, 3, 4, 6, 8)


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
    return f"{x.mean():+.4f} ± {x.std() / np.sqrt(x.size):.4f}（{x.mean() / (x.std() / np.sqrt(x.size)):.1f} 個標準誤）"


names = [f"{t}{i}" for t in ("orig", "n91", "n92") for i in range(4)]
HAVE6 = all(os.path.exists(f"{KE}/eval_cnn6/{n}.npz") for n in names)
HAVE3 = all(os.path.exists(f"{PROJ}/task1_kpers/pm3/{n}.npz") for n in names)
print(f"r06 評估：{'有' if HAVE6 else '沒有'}；PM3：{'有' if HAVE3 else '沒有'}", flush=True)
T, REST, C5, C6, PM2, PM3 = [], [], [], [], [], []
for tag in ("orig", "n91", "n92"):
    pools = json.load(open(POOLS[tag]))
    for i in range(4):
        T.append(np.array(pools[i]["q_true"]))
        d = base_mats(tag, i)
        REST.append(d["F"] + 10 * d["SK"] + d["E"])
        a = np.load(f"{KE}/eval_cnn5/{tag}{i}.npz")
        C5.append({k: a[k].astype(np.float64) for k in ("Cp", "SETp", "DISCp")})
        if HAVE6:
            b = np.load(f"{KE}/eval_cnn6/{tag}{i}.npz")
            C6.append({k: b[k].astype(np.float64) for k in ("Cp", "SETp", "DISCp")})
        PM2.append(np.load(f"{PROJ}/task1_kpers/pm2/{tag}{i}.npz")["PM2"].astype(np.float64))
        if HAVE3:
            PM3.append(np.load(f"{PROJ}/task1_kpers/pm3/{tag}{i}.npz")["PM3"].astype(np.float64))


def cnn(c):
    return c["Cp"] + 2 * c["SETp"] + 2 * c["DISCp"]


base = [score(REST[j] + cnn(C5[j]) + 4 * PM2[j], T[j]) for j in range(12)]
print(f"v2026-11-19c：原本 4 池 {np.mean([b.mean() for b in base[:4]]):.4f}、全新 8 池 {np.mean([b.mean() for b in base[4:]]):.4f}", flush=True)


def report(nm, dd):
    print(f"{nm}：原本 4 池 {ms(np.concatenate(dd[:4]))}；全新 8 池（主要）{ms(np.concatenate(dd[4:]))}；"
          f"12 池 {ms(np.concatenate(dd))}；各池 " + " ".join(f"{x.mean():+.4f}" for x in dd), flush=True)


if HAVE6:
    for j in range(12):
        print(f"{names[j]}：單獨 盤面 {score(C5[j]['Cp'], T[j]).mean():.4f}→{score(C6[j]['Cp'], T[j]).mean():.4f}、"
              f"整組 {score(C5[j]['SETp'], T[j]).mean():.4f}→{score(C6[j]['SETp'], T[j]).mean():.4f}、"
              f"判別 {score(C5[j]['DISCp'], T[j]).mean():.4f}→{score(C6[j]['DISCp'], T[j]).mean():.4f}", flush=True)
    report("主要一 r06 全換", [score(REST[j] + cnn(C6[j]) + 4 * PM2[j], T[j]) - base[j] for j in range(12)])
    report("參考 只換盤面", [score(REST[j] + C6[j]["Cp"] + 2 * C5[j]["SETp"] + 2 * C5[j]["DISCp"] + 4 * PM2[j], T[j]) - base[j]
                         for j in range(12)])

wB = None
if HAVE3:
    print("單獨：" + " ".join(f"{names[j]} PM2 {score(PM2[j], T[j]).mean():.3f}→PM3 {score(PM3[j], T[j]).mean():.3f}"
                           for j in range(12)), flush=True)
    for nm, f in (("主要二 PM2 換成 w·PM3", lambda j, w: REST[j] + cnn(C5[j]) + w * PM3[j]),
                  ("參考 4·PM2＋w·PM3", lambda j, w: REST[j] + cnn(C5[j]) + 4 * PM2[j] + w * PM3[j])):
        Sc = np.array([[score(f(j, w), T[j]).mean() for j in range(4)] for w in WS])
        hon = []
        for h in range(4):
            w = WS[int(np.argmax(Sc[:, [x for x in range(4) if x != h]].mean(1)))]
            hon.append(score(f(h, w), T[h]) - base[h])
        w = WS[int(np.argmax(Sc.mean(1)))]
        print(f"{nm}：原本 4 池誠實 {ms(np.concatenate(hon))}；四池挑 w={w}", flush=True)
        report(f"  {nm}（w={w}）", [score(f(j, w), T[j]) - base[j] for j in range(12)])
        if wB is None:
            wB = w

if HAVE6 and HAVE3:
    report(f"兩個一起（r06 ＋ {wB}·PM3）", [score(REST[j] + cnn(C6[j]) + wB * PM3[j], T[j]) - base[j] for j in range(12)])
