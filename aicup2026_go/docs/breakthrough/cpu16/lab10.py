"""11/18：候選版本在測試題上會改幾題？（只看，不寫正式 submission）
F0 = A 的配方在全部 985 位上學；F1 = F0 + Vdl（likc 依難度分組）；F2 = F1 + 每位 3×40 題。和 A（上傳的那份）逐題比。
"""
import csv
import sys

import numpy as np

import lab6
import lab7
from lab7 import BK, S, USE
from src.meta_blend import test_questions
from src.meta_matchmaking import decide, fit_model, logits, pack
from src.meta_shift import game_scalars, shift_bases
from src.meta_strength import apply, fit_theta
from src.meta_tied import fit_weights, question_tensor
from src.rank_metric import LEVEL_ORDER


def fit_all(mem, base, seeds):
    qs, lab = [], []
    for sd in seeds:
        q, l, _ = lab7.qset(base, 40, sd)
        qs += q
        lab.append(l)
    lab = np.concatenate(lab)
    n = np.array([len(q) for q in qs], float)
    ws = [fit_weights(question_tensor(m["F"], qs), lab, n, m["use"], m["beta"], 0.001) for m in mem]
    T, O = lab7.per_game_TO(mem, ws)
    d = pack(T, O, base["hd"], qs)
    mm = fit_model(d, lab, robust=True)
    th = fit_theta(logits(mm, d), shift_bases(lab7.qscalars(mem, qs), USE), n, lab, 0.0, 0.01)
    return ws, mm, th


def test_pred(v, ws, mm, th, sds):
    out = []
    for tag in ("test_public", "test_private"):
        zs, Fs = [], []
        for (k, name), m, sd in zip(BK.items(), mems[v], sds):
            z = np.load(f"{S}/{k}/feats_{tag}__{name}.npz")
            ze = np.load(f"{S}/{k}/extra_{tag}__{name}.npz")
            F, _ = lab6.ext_channels(z, ze)
            zs.append(z)
            Fs.append(F / sd)
        tm = [dict(F=F, cn=m["cn"], use=m["use"], G=game_scalars(z)) for F, m, z in zip(Fs, mems[v], zs)]
        T, O = lab7.per_game_TO(tm, ws)
        names = [str(x) for x in zs[0]["names"]]
        X = np.asarray(zs[0]["X"], np.float64)
        hd = (X[:, names.index("hd1")] > 0.5) * np.where(X[:, names.index("black")] > 0.5, 1.0, -1.0)
        qs, keys = test_questions(zs[0])
        n = np.array([len(q) for q in qs], float)
        L = apply(logits(mm, pack(T, O, hd, qs)), shift_bases(lab7.qscalars(tm, qs), USE), n, 0.0, th)
        out += [(k_, LEVEL_ORDER[int(x)]) for k_, x in zip(keys, decide(L))]
    return out


A = {r[0]: r[1] for r in csv.reader(open(f"{S}/rel16b/sub.csv")) if r[0] != "question_id"}
mems = {}
for name, v, seeds in (("F0", "V0", (1,)), ("F1", "Vdl", (1,)), ("F2", "Vdl", (1, 11, 21))):
    if v not in mems:
        mems[v], base = lab6.load_pool_ext(v)
        mems[v + "_sd"] = lab6.LAST_SD
    ws, mm, th = fit_all(mems[v], base, seeds)
    pred = test_pred(v, ws, mm, th, mems[v + "_sd"])
    diff = [(k, A[k], p) for k, p in pred if A[k] != p]
    lv = {x: i for i, x in enumerate(LEVEL_ORDER)}
    far = sum(abs(lv[a] - lv[p]) > 1 for _, a, p in diff)
    print(f"{name}：和 A 不同 {len(diff)} / {len(pred)} 題（public {sum(k.startswith('pub') for k, _, _ in diff)}、"
          f"private {sum(k.startswith('priv') for k, _, _ in diff)}；差兩級以上 {far}）  ε={mm.params()['eps_o']:.2f} σ_m={mm.params()['sigma_m']:.2f}",
          flush=True)
    with open(f"{S}/cpu18/pred_{name}.csv", "w", newline="") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(["question_id", "pred_rank"])
        w.writerows(pred)
