"""研究（11/19 晚上）：cnnid_r05（每盤 64 手）換掉 r04，對 v2026-11-19b 有沒有進步？（Colab CPU，幾秒）

事先定好（看結果之前）：
  * 基準 = v2026-11-19b：F + 10·SK + E + C(r04) + 2·SET(r04) + 2·DISC(r04) + 4·PM2。
  * 主要：盤面／整組／判別三個都換成 r05（eval_cnn5），權重全部不動；全新 8 池逐題配對 > 2 個標準誤才採用。
  * 參考：原本 4 池、12 池；只換盤面這一項；各池單獨分數。
用法：python comb_r05.py <PROJ>
"""
import json
import sys

import numpy as np

PROJ = sys.argv[1]
K = f"{PROJ}/task1_kprof"
KE = f"{PROJ}/task1_embset"
POOLS = {"orig": f"{K}/probe_pools.json", "n91": f"{KE}/newpools_pools.json", "n92": f"{K}/newpools2_pools.json"}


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
    return f"{x.mean():+.4f} ± {x.std() / np.sqrt(x.size):.4f}"


res = {"base": [], "main": [], "c_only": []}
names = []
for tag in ("orig", "n91", "n92"):
    pools = json.load(open(POOLS[tag]))
    for i in range(4):
        t = np.array(pools[i]["q_true"])
        d = base_mats(tag, i)
        a = np.load(f"{KE}/eval_cnn4/{tag}{i}.npz")
        b = np.load(f"{KE}/eval_cnn5/{tag}{i}.npz")
        pm2 = np.load(f"{PROJ}/task1_kpers/pm2/{tag}{i}.npz")["PM2"].astype(np.float64)
        rest = d["F"] + 10 * d["SK"] + d["E"] + 4 * pm2
        res["base"].append(score(rest + a["Cp"] + 2 * a["SETp"] + 2 * a["DISCp"], t))
        res["main"].append(score(rest + b["Cp"] + 2 * b["SETp"] + 2 * b["DISCp"], t))
        res["c_only"].append(score(rest + b["Cp"] + 2 * a["SETp"] + 2 * a["DISCp"], t))
        names.append(f"{tag}{i}")
        print(f"{tag}{i}：單獨 盤面 {score(a['Cp'], t).mean():.4f}→{score(b['Cp'], t).mean():.4f}、整組 {score(a['SETp'], t).mean():.4f}→{score(b['SETp'], t).mean():.4f}、"
              f"判別 {score(a['DISCp'], t).mean():.4f}→{score(b['DISCp'], t).mean():.4f}；融合 v19b {res['base'][-1].mean():.4f} → r05 {res['main'][-1].mean():.4f}", flush=True)
for nm, sel in (("原本 4 池", range(4)), ("全新 8 池（主要）", range(4, 12)), ("12 池", range(12))):
    dm = np.concatenate([res["main"][j] - res["base"][j] for j in sel])
    dc = np.concatenate([res["c_only"][j] - res["base"][j] for j in sel])
    print(f"{nm}：v19b {np.mean([res['base'][j].mean() for j in sel]):.4f}；r05 全換 {ms(dm)}；只換盤面 {ms(dc)}", flush=True)
