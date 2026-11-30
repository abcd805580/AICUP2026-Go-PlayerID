"""報告用（11/23）：最終版 v2026-11-23b 在 12 個模擬池上的「每個訊號單獨」「拿掉一個訊號」「依序加上去」「分盤數」。
不訓練、不改任何權重，只讀已經算好的矩陣（和 comb_tta.py、pm3tta.py 同一批），Colab CPU 幾秒。
權重 = v2026-11-23b：F + 10·SK + E + C + 2·SET + 2·DISC + 6·PM3t
（SK = 風格 r09＋k02、E = emb_t2_r02、C／SET／DISC = cnnid_r05 8 向＋SET 10 個種子（eval_cnn5tta_s10）、PM3t = 個人化落子 8 向（task1_kpers/pm3tta））。
和 ablation_v20.py 只差讀的矩陣與 PM 的權重。
用法：python ablation_v23b.py <PROJ>   → 印出結果，並寫 <PROJ>/task1_reproduce/ablation_v23b.json
"""
import json
import os
import sys

import numpy as np

PROJ = sys.argv[1]
K = f"{PROJ}/task1_kprof"
KE = f"{PROJ}/task1_embset"
POOLS = {"orig": f"{K}/probe_pools.json", "n91": f"{KE}/newpools_pools.json", "n92": f"{K}/newpools2_pools.json"}
W = {"F": 1.0, "SK": 10.0, "E": 1.0, "C": 1.0, "SET": 2.0, "DISC": 2.0, "PM3": 6.0}
NAMES = {"F": "指紋", "SK": "風格", "E": "序列向量", "C": "盤面認人", "SET": "整組比對", "DISC": "候選間判別", "PM3": "個人化落子"}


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
    return {"mean": float(x.mean()), "se": float(se)}


T, M, SZ, TAG = [], [], [], []
for tag in ("orig", "n91", "n92"):
    pools = json.load(open(POOLS[tag]))
    for i in range(4):
        T.append(np.array(pools[i]["q_true"]))
        P = pools[i]
        SZ.append(np.array(P["q_size"] if "q_size" in P else [len(q) for q in P.get("q_rows", [])] or [0] * len(P["q_true"])))
        TAG.append(f"{tag}{i}")
        d = base_mats(tag, i)
        a = np.load(f"{KE}/eval_cnn5tta_s10/{tag}{i}.npz")
        M.append({"F": d["F"], "SK": d["SK"], "E": d["E"], "C": a["Cp"].astype(np.float64),
                  "SET": a["SETp"].astype(np.float64), "DISC": a["DISCp"].astype(np.float64),
                  "PM3": np.load(f"{PROJ}/task1_kpers/pm3tta/{tag}{i}.npz")["PM3t"].astype(np.float64)})


def fuse(j, w):
    return sum(w[k] * M[j][k] for k in w if w[k])


def per_q(w):
    return [score(fuse(j, w), T[j]) for j in range(12)]


def summary(sc):
    return {"orig4": ms(np.concatenate(sc[:4])), "fresh8": ms(np.concatenate(sc[4:])), "all12": ms(np.concatenate(sc))}


out = {}
final = per_q(W)
out["final"] = summary(final)
out["final_by_pool"] = {TAG[j]: float(final[j].mean()) for j in range(12)}
print(f"最終版：原本 4 池 {out['final']['orig4']['mean']:.4f}、全新 8 池 {out['final']['fresh8']['mean']:.4f}、"
      f"12 池 {out['final']['all12']['mean']:.4f}", flush=True)

out["alone"] = {}
for k in W:
    sc = per_q({k: 1.0})
    out["alone"][k] = summary(sc)
    print(f"  {NAMES[k]}（{k}）單獨：12 池 {out['alone'][k]['all12']['mean']:.4f}", flush=True)

out["drop_one"] = {}
for k in W:
    sc = per_q(dict(W, **{k: 0.0}))
    d = [a - b for a, b in zip(sc, final)]
    out["drop_one"][k] = summary(d)
    s = out["drop_one"][k]["all12"]
    print(f"  拿掉 {NAMES[k]}：12 池 {s['mean']:+.4f} ± {s['se']:.4f}（全新 8 池 {out['drop_one'][k]['fresh8']['mean']:+.4f}）",
          flush=True)

out["cumulative"] = []
w = {}
for k in ("F", "SK", "E", "C", "SET", "DISC", "PM3"):
    w[k] = W[k]
    s = summary(per_q(w))
    out["cumulative"].append({"added": k, **s})
    print(f"  依序加到 {NAMES[k]}：12 池 {s['all12']['mean']:.4f}", flush=True)

out["by_size"] = {}
for n in (1, 2, 3, 5):
    f_only = np.concatenate([score(M[j]["F"], T[j])[SZ[j] == n] for j in range(12)])
    fin = np.concatenate([final[j][SZ[j] == n] for j in range(12)])
    out["by_size"][str(n)] = {"F_only": float(f_only.mean()), "final": float(fin.mean()), "n": int(fin.size)}
    print(f"  {n} 盤題（{fin.size} 題）：只有指紋 {f_only.mean():.4f} → 最終版 {fin.mean():.4f}", flush=True)

dst = f"{PROJ}/task1_reproduce/ablation_v23b.json"
os.makedirs(os.path.dirname(dst), exist_ok=True)
with open(dst, "w", encoding="utf-8") as f:
    json.dump(out, f, ensure_ascii=False, indent=1)
print("->", dst)
