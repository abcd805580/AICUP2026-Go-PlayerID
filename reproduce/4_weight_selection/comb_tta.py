"""研究（11/23）：盤面認人向量做 8 向 TTA、整組模型改 10 個種子，對 v2026-11-20 有沒有進步？（Colab CPU，幾秒）

事先定好（看結果之前）：
  * 基準 = v2026-11-20：F + 10·SK + E + C + 2·SET + 2·DISC + 8·PM3（C／SET／DISC = cnnid_r05、SET 5 個種子 = eval_cnn5）。
  * 候選（權重全部不動，只換 C／SET／DISC 的矩陣）：
      A  = cnnid_r05 TTA 8 向、SET 5 個種子（eval_cnn5tta）
      B  = cnnid_r05 原本、SET 10 個種子（eval_cnn5s10）
      AB = TTA 8 向、SET 10 個種子（eval_cnn5tta_s10）
  * 只用原本 4 池的平均挑一個候選；挑到的那個在全新 8 池逐題配對對基準 > 2 個標準誤才採用。
  * 參考：每個候選的原本 4 池／全新 8 池／12 池；只換盤面一項；各訊號單獨分數。
結果寫到 <PROJ>/task1_embed/tta_decision.json（adopt：採用哪一個，沒有就是 null）。
用法：python comb_tta.py <PROJ>
"""
import json
import os
import sys

import numpy as np

PROJ = sys.argv[1]
K = f"{PROJ}/task1_kprof"
KE = f"{PROJ}/task1_embset"
POOLS = {"orig": f"{K}/probe_pools.json", "n91": f"{KE}/newpools_pools.json", "n92": f"{K}/newpools2_pools.json"}
VARS = {"A": "eval_cnn5tta", "B": "eval_cnn5s10", "AB": "eval_cnn5tta_s10"}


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


def stat(x):
    se = x.std() / np.sqrt(x.size)
    return float(x.mean()), float(se)


def fmt(x):
    m, se = stat(x)
    return f"{m:+.4f} ± {se:.4f}（{m / se if se > 0 else 0:.1f} 個標準誤）"


have = {v: all(os.path.exists(f"{KE}/{d}/{t}{i}.npz") for t in ("orig", "n91", "n92") for i in range(4)) for v, d in VARS.items()}
print("有哪些候選：" + "、".join(f"{v} {'有' if h else '沒有'}" for v, h in have.items()), flush=True)
res = {"base": []}
res.update({v: [] for v in VARS if have[v]})
res.update({f"{v}_c": [] for v in VARS if have[v]})
for tag in ("orig", "n91", "n92"):
    pools = json.load(open(POOLS[tag]))
    for i in range(4):
        t = np.array(pools[i]["q_true"])
        d = base_mats(tag, i)
        a = np.load(f"{KE}/eval_cnn5/{tag}{i}.npz")
        pm3 = np.load(f"{PROJ}/task1_kpers/pm3/{tag}{i}.npz")["PM3"].astype(np.float64)
        rest = d["F"] + 10 * d["SK"] + d["E"] + 8 * pm3
        res["base"].append(score(rest + a["Cp"] + 2 * a["SETp"] + 2 * a["DISCp"], t))
        line = f"{tag}{i}：v2026-11-20 {res['base'][-1].mean():.4f}"
        for v, dname in VARS.items():
            if not have[v]:
                continue
            b = np.load(f"{KE}/{dname}/{tag}{i}.npz")
            res[v].append(score(rest + b["Cp"] + 2 * b["SETp"] + 2 * b["DISCp"], t))
            res[f"{v}_c"].append(score(rest + b["Cp"] + 2 * a["SETp"] + 2 * a["DISCp"], t))
            line += (f"｜{v} {res[v][-1].mean():.4f}（單獨 盤面 {score(a['Cp'], t).mean():.3f}→{score(b['Cp'], t).mean():.3f}、"
                     f"整組 {score(a['SETp'], t).mean():.3f}→{score(b['SETp'], t).mean():.3f}、判別 {score(a['DISCp'], t).mean():.3f}→{score(b['DISCp'], t).mean():.3f}）")
        print(line, flush=True)

out = {"candidates": {}}
for v in VARS:
    if not have[v]:
        continue
    row = {}
    for nm, sel in (("orig4", range(4)), ("fresh8", range(4, 12)), ("all12", range(12))):
        dm = np.concatenate([res[v][j] - res["base"][j] for j in sel])
        dc = np.concatenate([res[f"{v}_c"][j] - res["base"][j] for j in sel])
        row[nm] = stat(dm)
        row[nm + "_c_only"] = stat(dc)
        print(f"{v} {nm}：{fmt(dm)}；只換盤面 {fmt(dc)}", flush=True)
    row["orig4_mean"] = float(np.mean([res[v][j].mean() for j in range(4)]))
    out["candidates"][v] = row
cands = list(out["candidates"])
pick = max(cands, key=lambda v: out["candidates"][v]["orig4_mean"]) if cands else None
adopt = None
if pick:
    m, se = out["candidates"][pick]["fresh8"]
    adopt = pick if se > 0 and m > 2 * se else None
    print(f"原本 4 池挑到 {pick}（{out['candidates'][pick]['orig4_mean']:.4f}；基準 "
          f"{np.mean([res['base'][j].mean() for j in range(4)]):.4f}）；全新 8 池 {m:+.4f} ± {se:.4f} → "
          f"{'採用' if adopt else '不採用'}", flush=True)
out["pick"], out["adopt"] = pick, adopt
with open(f"{PROJ}/task1_embed/tta_decision.json", "w", encoding="utf-8") as f:
    json.dump(out, f, ensure_ascii=False, indent=1)
print("->", f"{PROJ}/task1_embed/tta_decision.json", flush=True)
