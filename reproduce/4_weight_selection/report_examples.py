"""報告用（11/27）：最終版 v2026-11-23b 在 12 個模擬池上的成功／失敗例子與錯誤分析（CPU，幾十秒，不訓練）。
只讀已算好的矩陣（和 ablation_v23b.py 同一批）：
  F、SK（風格 r09＋k02）、E（emb_t2_r02）、C／SET／DISC（eval_cnn5tta_s10）、PM3t（task1_kpers/pm3tta）。
輸出（印出並寫 <PROJ>/task1_reproduce/report_examples.json）：
  * 每種題目盤數：最終版第 1 名命中率、前 5 名命中率、平均分數；每個訊號單獨的第 1 名命中率
  * 失敗題（正解不在前 5 名）正解的名次分布；猜錯第 1 名時，猜的人和正解是不是同一個等級
  * 例子：全新池 n910 裡 (a) 指紋單獨猜錯、融合後第 1 名的 1 盤題；(b) 融合後仍不在前 5 名的 1 盤題；(c) 5 盤題的成功例
    每個例子列出正解在各訊號單獨排序下的名次與融合後的名次
用法：python report_examples.py <PROJ>
"""
import json
import os
import sys

import numpy as np

PROJ = sys.argv[1]
K = f"{PROJ}/task1_kprof"
KE = f"{PROJ}/task1_embset"
POOLS = {"orig": f"{K}/probe_pools.json", "n91": f"{KE}/newpools_pools.json", "n92": f"{K}/newpools2_pools.json"}
W = {"F": 1.0, "SK": 10.0, "E": 1.0, "C": 1.0, "SET": 2.0, "DISC": 2.0, "PM3t": 6.0}
SIG = list(W)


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


def ranks(S, t):
    return (S > S[np.arange(len(t)), t][:, None]).sum(1) + 1


def score(r):
    return np.where(r <= 5, np.exp(-(r - 1.0)), 0.0)


labels = None
hold = np.load(f"{PROJ}/task1_embed/r09_holdout_games.npy")
for p in ("/content/data/train/labels.npy", f"{PROJ}/packed/train/labels.npy"):
    if os.path.exists(p):
        labels = np.load(p, mmap_mode="r")
        break

rows = []          # 每題一列：pool、題號、盤數、各訊號名次、融合名次、猜的第 1 名、正解
for tag in ("orig", "n91", "n92"):
    pools = json.load(open(POOLS[tag]))
    for i in range(4):
        P = pools[i]
        t = np.array(P["q_true"])
        nq = np.array([len(q) for q in P["q_rows"]])
        d = base_mats(tag, i)
        a = np.load(f"{KE}/eval_cnn5tta_s10/{tag}{i}.npz")
        M = {"F": d["F"], "SK": d["SK"], "E": d["E"], "C": a["Cp"].astype(np.float64),
             "SET": a["SETp"].astype(np.float64), "DISC": a["DISCp"].astype(np.float64),
             "PM3t": np.load(f"{PROJ}/task1_kpers/pm3tta/{tag}{i}.npz")["PM3t"].astype(np.float64)}
        fused = sum(W[k] * M[k] for k in SIG)
        rk = {k: ranks(M[k], t) for k in SIG}
        rf = ranks(fused, t)
        top1 = fused.argmax(1)
        lev = None
        if labels is not None:
            cand_lv = np.array([int(np.bincount(np.asarray(labels[hold[np.array(c)]])).argmax()) for c in P["cand_rows"]])
            lev = cand_lv
        for q in range(len(t)):
            rows.append({"pool": f"{tag}{i}", "q": q, "n": int(nq[q]), "final": int(rf[q]),
                         **{k: int(rk[k][q]) for k in SIG}, "true": int(t[q]), "top1": int(top1[q]),
                         "same_level": (bool(lev[top1[q]] == lev[t[q]]) if lev is not None else None),
                         "true_level": (int(lev[t[q]]) if lev is not None else None)})

out = {"by_size": {}, "signal_top1_by_size": {}}
for n in (1, 2, 3, 5):
    R = [r for r in rows if r["n"] == n]
    f = np.array([r["final"] for r in R])
    out["by_size"][n] = {"questions": len(R), "top1": float((f == 1).mean()), "top5": float((f <= 5).mean()),
                         "score": float(score(f).mean())}
    out["signal_top1_by_size"][n] = {k: float(np.mean([r[k] == 1 for r in R])) for k in SIG}
f = np.array([r["final"] for r in rows])
out["overall"] = {"questions": len(rows), "top1": float((f == 1).mean()), "top5": float((f <= 5).mean()),
                  "score": float(score(f).mean())}
miss = f[f > 5]
out["miss_rank_hist"] = {"6-10": int(((miss >= 6) & (miss <= 10)).sum()), "11-50": int(((miss >= 11) & (miss <= 50)).sum()),
                         "51+": int((miss > 50).sum()), "total_miss": int(miss.size)}
wrong = [r for r in rows if r["final"] != 1 and r["same_level"] is not None]
if wrong:
    out["wrong_top1_same_level"] = float(np.mean([r["same_level"] for r in wrong]))
    out["wrong_top1_same_level_by_chance"] = None   # 依候選等級分布的機率，下面估
    lv_all = [r["true_level"] for r in rows]
    cnt = np.bincount(lv_all, minlength=10) / len(lv_all)
    out["wrong_top1_same_level_by_chance"] = float((cnt ** 2).sum())

# 例子：全新池 n910
ex = [r for r in rows if r["pool"] == "n910"]
pick = {}
a = [r for r in ex if r["n"] == 1 and r["F"] > 5 and r["final"] == 1]
pick["success_1game"] = sorted(a, key=lambda r: -r["F"])[:3]
b = [r for r in ex if r["n"] == 1 and r["final"] > 5]
pick["failure_1game"] = sorted(b, key=lambda r: r["final"])[:3]
c = [r for r in ex if r["n"] == 5 and r["F"] > 1 and r["final"] == 1]
pick["success_5game"] = sorted(c, key=lambda r: -r["F"])[:2]
d5 = [r for r in ex if r["n"] == 5 and r["final"] > 5]
pick["failure_5game"] = d5[:2]
out["examples_n910"] = pick
out["n910_counts"] = {"1game_F_wrong_final_right": len(a), "1game_final_miss": len(b), "5game_final_miss": len(d5)}

dst = f"{PROJ}/task1_reproduce/report_examples.json"
with open(dst, "w", encoding="utf-8") as fh:
    json.dump(out, fh, ensure_ascii=False, indent=1)
print(json.dumps(out, ensure_ascii=False))
print("->", dst)
