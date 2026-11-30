"""11/18 實驗 2（只用 CPU，資料由 notebook 25.1 的 src.move_extra 產生）：每一手的證據換個合併法，值不值得？

和 lab7 一樣：保留＋驗證 985 位、5 折、整條流程在折內學、同一批測試題配對比較。每個主幹的每盤合併權重換成：
  V0   A 挑到的證據種類（參照）
  Vd   likc、lp 換成依難度分三組（likc_we0/1/2、lp_we0/1/2；三組權重一樣時 = V0）
  Vc1  likc 換成每一手截在 ±1 的平均       Vc2  截在 ±2
  Vv   多一種「每一手投一票」（vote）
  Vdl / Vdp  只有 likc／只有 lp 依難度分組
用法：python lab6.py V0 Vd Vc1 Vc2 Vv（extra 檔放在 scratchpad/<主幹>/extra_<tag>__<主幹>.npz）
"""
import json
import sys
import time

import numpy as np

import lab7
from lab7 import BK, S
from src.meta_shift import game_scalars
from src.meta_tied import channels, per_player_se, score


def ext_channels(z, ze):
    """原本的 18 種 + extra 的 18 種（每一方 9 種），每種在 10 個等級之間減掉平均。"""
    F, cn = channels(z)
    assert np.array_equal(np.asarray(z["games"]), np.asarray(ze["games"])), "extra 和特徵檔的盤不一樣"
    names = [str(n) for n in ze["names"]]
    col = {n: i for i, n in enumerate(names)}
    X = ze["X"].astype(np.float64)
    out, en = [], []
    for s in "to":
        for c in ("likc_we0", "likc_we1", "likc_we2", "lp_we0", "lp_we1", "lp_we2", "likc_clip1", "likc_clip2", "vote"):
            B = np.stack([X[:, col[f"{s}_{c}_{k}"]] for k in range(10)], 1)
            out.append(B - B.mean(1, keepdims=True))
            en.append(f"{s}_{c}")
    return np.concatenate([F, np.stack(out, 2)], 2), list(cn) + en


def variant_channels(base_w, v):
    """A 挑到的通道 → 這個變體要用的通道名稱。"""
    ch = list(base_w)
    if v == "Vd":
        ch = [c for c in ch if c[2:] not in ("likc", "lp")] + [f"{s}_{b}_we{e}" for s in "to" for b in ("likc", "lp") for e in range(3)]
    elif v == "Vdl":                     # 只有 likc 分組
        ch = [c for c in ch if c[2:] != "likc"] + [f"{s}_likc_we{e}" for s in "to" for e in range(3)]
    elif v == "Vdp":                     # 只有 lp 分組
        ch = [c for c in ch if c[2:] != "lp"] + [f"{s}_lp_we{e}" for s in "to" for e in range(3)]
    elif v in ("Vc1", "Vc2"):
        ch = [c if c[2:] != "likc" else f"{c[:2]}likc_clip{v[-1]}" for c in ch]
    elif v == "Vv":
        ch = ch + ["t_vote", "o_vote"]
    return ch


LAST_SD = []


def load_pool_ext(v):
    global LAST_SD
    mem, base, sds = [], None, []
    for k, name in BK.items():
        chj = json.load(open(f"{S}/{k}/mk/meta_tied_choice.json"))
        zs = [np.load(f"{S}/{k}/feats_{t}__{name}.npz") for t in ("holdout", "val")]
        zes = [np.load(f"{S}/{k}/extra_{t}__{name}.npz") for t in ("holdout", "val")]
        Fs, cn = zip(*[ext_channels(z, ze) for z, ze in zip(zs, zes)])
        cn = cn[0]
        F = np.concatenate(Fs)
        sd = F[: len(zs[0]["y"])].reshape(-1, F.shape[2]).std(0)           # 在保留玩家上的標準差（和 meta_tied 一樣只是刻度）
        F = F / sd
        sds.append(sd)
        want = variant_channels(chj["best"]["weights"], v)
        mem.append(dict(F=F, cn=cn, use=[cn.index(c) for c in want], beta=chj["best"]["beta"],
                        G=np.concatenate([game_scalars(z) for z in zs])))
        if base is None:
            names = [str(n) for n in zs[0]["names"]]
            X = np.concatenate([np.asarray(z["X"], np.float64) for z in zs])
            hd = (X[:, names.index("hd1")] > 0.5) * np.where(X[:, names.index("black")] > 0.5, 1.0, -1.0)
            base = dict(player=np.concatenate([z["player"] for z in zs]), y=np.concatenate([z["y"] for z in zs]).astype(int),
                        hd=hd, src=np.concatenate([np.full(len(z["y"]), i) for i, z in enumerate(zs)]))
    LAST_SD = sds
    return mem, base


def main(vs):
    t0 = time.time()
    res = {}
    for v in vs:
        mem, base = load_pool_ext(v)
        qt_all, labt_all, pqt_all = lab7.qset(base, 80, 2)
        up = np.unique(pqt_all)
        fold_of = dict(zip(up, lab7.player_folds(up, 5)))
        pf = np.array([fold_of[p] for p in pqt_all])
        allp = np.unique(base["player"])
        sc = np.zeros(len(qt_all))
        for k in range(5):
            te = np.nonzero(pf == k)[0]
            trp = np.array([p for p in allp if fold_of.get(p, -1) != k])
            o = lab7.run_fold(mem, base, trp, ([qt_all[i] for i in te], labt_all[te]))
            sc[te] = score(o["L"], labt_all[te])
        res[v] = sc
        src_q = np.array([base["src"][q[0]] for q in qt_all])
        line = f"{v:4s} 全部 {sc.mean():.4f}  保留 {sc[src_q == 0].mean():.4f}  驗證 {sc[src_q == 1].mean():.4f}"
        if "V0" in res and v != "V0":
            dd = sc - res["V0"]
            line += f" | 對 V0 {dd.mean():+.4f} ± {per_player_se(dd, pqt_all):.4f}（保留 {dd[src_q == 0].mean():+.4f}、驗證 {dd[src_q == 1].mean():+.4f}）"
        print(line + f"  [{time.time() - t0:.0f}s]", flush=True)
    np.savez(f"{S}/cpu18/lab6_{'_'.join(vs)}.npz", **res)


if __name__ == "__main__":
    main(sys.argv[1:] or ["V0", "Vd", "Vc1", "Vc2", "Vv"])
