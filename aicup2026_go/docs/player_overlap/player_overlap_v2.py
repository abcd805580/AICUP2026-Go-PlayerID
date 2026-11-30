"""診斷 v2：競賽二測試題的玩家，是不是訓練集裡的同一批帳號（不同的棋）？

只回答「有沒有重疊、大約多少比例」。不讀訓練標籤、不產生 submission。

方法：競賽一的行為指紋（src.task1_fingerprint，fp_v2）。候選人 = 訓練集每一位玩家，題目 = 測試題。
對照組（訓練玩家 N 位，各留出和測試題一樣多的盤數當題目，其餘的棋留在候選庫）：
  正對照 = 本人在候選庫裡；負對照 = 同一批題目，把本人那一欄遮掉（等於「沒看過的玩家」）。
測試題的「第一名和第二名的差」像哪一組，就知道有沒有重疊；
重疊比例 π ≈ (測試題超過門檻的比例 − 負對照) / (正對照 − 負對照)，門檻取負對照的幾個分位數。

v1（player_overlap.py，11/09）只用開局 token 的單一語言模型，正對照只認得出 2%，沒有檢定力，作廢。

  python player_overlap_v2.py --code /content/aicup2026_go --train /content/data/train \
      --tests /content/data/test_public /content/data/test_private --out .../overlap/player_overlap_v2
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from multiprocessing import Pool as MPool
from pathlib import Path

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--code", type=Path, default=Path("/content/aicup2026_go"))
ap.add_argument("--train", type=Path, default=Path("/content/data/train"))
ap.add_argument("--tests", type=Path, nargs="+", default=[Path("/content/data/test_public"), Path("/content/data/test_private")])
ap.add_argument("--out", type=Path, required=True)
ap.add_argument("--n-ctrl", type=int, default=1000)
ap.add_argument("--min-left", type=int, default=5, help="對照玩家留出題目後，候選庫裡至少還要剩幾盤")
ap.add_argument("--procs", type=int, default=0)
ap.add_argument("--canon", action="store_true", help="每盤先做對稱正規化（測試題若被隨機旋轉/翻轉）")
ap.add_argument("--seed", type=int, default=7)
A = ap.parse_args()
sys.path.insert(0, str(A.code))

import scipy.sparse as sp  # noqa: E402

from src.go_board import STRIDE  # noqa: E402
from src.task1_fingerprint import (REL_BINS, TOKEN_FAMILIES, FPConfig, Games, Vocab, cosine, doc_mean,  # noqa: E402
                                   extract_docs, fit_lda, lm_scores, tfidf_scores)
from src.task1_sim import zrows  # noqa: E402

T0 = time.time()
CFG = FPConfig(canon=A.canon)


def log(*a):
    print(f"[{time.time() - T0:6.0f}s]", *a, flush=True)


class Multi:
    """把幾個 packed 目錄接成一個（題目來自訓練集的對照組 + 兩份測試檔）。"""

    def __init__(self, roots):
        self.parts = [Games(r) for r in roots]
        self.base = np.cumsum([0] + [g.n for g in self.parts])
        self.tcolor = np.concatenate([g.tcolor for g in self.parts])
        self.n = int(self.base[-1])

    def mv(self, g: int) -> np.ndarray:
        i = int(np.searchsorted(self.base, g, side="right") - 1)
        return self.parts[i].mv(g - int(self.base[i]))


def _work(job):
    roots, docs, n_open, canon = job
    games = Games(roots[0]) if len(roots) == 1 else Multi(roots)
    return extract_docs(games, docs, (0, None), n_open, canon, None, 0, False)


def extract_par(roots, docs, procs: int, what: str):
    """extract_docs 的平行版：照棋譜數切塊（玩家的盤數差很多），文件編號接回原本的順序。"""
    sizes = np.array([len(d) for d in docs])
    n_chunks = max(1, min(len(docs), procs * 12))
    cut = np.searchsorted(np.cumsum(sizes), np.linspace(0, sizes.sum(), n_chunks + 1)[1:-1])
    bounds = np.unique(np.concatenate([[0], cut, [len(docs)]]))
    jobs = [(roots, docs[a:b], CFG.n_open, CFG.canon) for a, b in zip(bounds[:-1], bounds[1:])]
    if procs > 1:
        with MPool(procs) as pool:
            res = []
            for i, r in enumerate(pool.imap(_work, jobs, chunksize=1)):
                res.append(r)
                if (i + 1) % max(1, len(jobs) // 6) == 0:
                    log(f"  {what}：{i + 1}/{len(jobs)} 塊")
    else:
        res = [_work(j) for j in jobs]
    tok = {f: [[], [], [], []] for f in TOKEN_FAMILIES}
    sdoc, sX = [], []
    for a, (t, (sd, X)) in zip(bounds[:-1], res):
        for f in TOKEN_FAMILIES:
            d, ctx, tk, c = t[f]
            tok[f][0].append(d.astype(np.int64) + int(a))
            tok[f][1].append(ctx)
            tok[f][2].append(tk)
            tok[f][3].append(c)
        if len(sd):
            sdoc.append(sd + int(a))
            sX.append(X)
    tok = {f: tuple(np.concatenate(x) for x in p) for f, p in tok.items()}
    return tok, (np.concatenate(sdoc), np.concatenate(sX))


def main():
    import os
    procs = A.procs or max(1, (os.cpu_count() or 2))
    rng = np.random.default_rng(A.seed)
    tr = Games(A.train)
    sid = np.asarray(tr.set_id).astype(np.int64)
    npl = int(sid.max()) + 1
    cnt = np.bincount(sid, minlength=npl)
    tests = [Games(d) for d in A.tests]
    tsid = [np.asarray(t.set_id).astype(np.int64) for t in tests]
    tsize = np.concatenate([np.bincount(s) for s in tsid])
    log(f"訓練 {tr.n} 盤 / {npl} 位玩家（盤數 中位 {int(np.median(cnt))}、<10 盤 {int((cnt < 10).sum())} 位）｜"
        f"測試 {[int(s.max()) + 1 for s in tsid]} 題，每題盤數 {int(tsize.min())}~{int(tsize.max())}（平均 {tsize.mean():.1f}）｜{procs} 個行程")

    # 方向檢查：第一手（黑）落在哪一個象限。測試題若被隨機旋轉/翻轉，四個象限會變平均。
    def first_quadrants(g: Games, n=20000):
        pick = np.linspace(0, g.n - 1, min(n, g.n)).astype(int)
        xy = np.array([int(g.moves[g.offsets[i]]) % STRIDE for i in pick if g.offsets[i + 1] > g.offsets[i]])
        xy = xy[xy < 361]
        r, c = np.divmod(xy, 19)
        q = (r > 9) * 2 + (c > 9) * 1
        on = (r != 9) & (c != 9)
        return (np.bincount(q[on], minlength=4) / max(on.sum(), 1)).round(3).tolist()
    quad = {"train": first_quadrants(tr), **{d.name: first_quadrants(t) for d, t in zip(A.tests, tests)}}
    log("第一手象限分布（左上/右上/左下/右下）", quad)

    # ---- 對照組：留出的盤數照測試題的分布抽
    ok = np.nonzero(cnt >= 5 + A.min_left)[0]
    ctrl = rng.choice(ok, min(A.n_ctrl, ok.size), replace=False)
    order = np.argsort(sid, kind="stable")
    starts = np.concatenate([[0], np.cumsum(cnt)])
    by_player = [order[starts[p]:starts[p + 1]] for p in range(npl)]
    held = np.zeros(tr.n, bool)
    q_ctrl, q_size = [], []
    for p in ctrl:
        s = int(min(rng.choice(tsize), cnt[p] - A.min_left))
        g = rng.choice(by_player[p], s, replace=False)
        held[g] = True
        q_ctrl.append(np.sort(g))
        q_size.append(s)
    q_size = np.array(q_size)
    cand_docs = [by_player[p][~held[by_player[p]]] for p in range(npl)]
    left = np.array([len(d) for d in cand_docs])
    assert left.min() >= 1
    # 題目文件：對照（訓練集的棋）＋ 各測試檔（接在後面，編號要加上前面目錄的盤數）
    q_docs = list(q_ctrl)
    base = tr.n
    spans = {"ctrl": (0, len(q_ctrl))}
    for d, t, s in zip(A.tests, tests, tsid):
        o = np.argsort(s, kind="stable")
        st = np.concatenate([[0], np.cumsum(np.bincount(s))])
        docs = [o[st[i]:st[i + 1]] + base for i in range(len(st) - 1)]
        spans[d.name] = (len(q_docs), len(q_docs) + len(docs))
        q_docs += docs
        base += t.n
    nC, nQ = npl, len(q_docs)

    tok_c, sty_c = extract_par([A.train], cand_docs, procs, "候選庫")
    log(f"候選庫特徵完成（{int(left.sum())} 盤）")
    tok_q, sty_q = extract_par([A.train] + list(A.tests), q_docs, min(procs, 4), "題目")
    log(f"題目特徵完成（{nQ} 題）")

    # ---- 各訊號的相似度（全體分布 = 候選庫本身，也就是訓練集扣掉留出的棋）
    sig = {}
    vsize = {"o1": STRIDE, "o2": STRIDE, "o3": STRIDE, "abs": STRIDE, "rel": REL_BINS}
    for f in TOKEN_FAMILIES:
        voc = Vocab([tok_c[f], tok_q[f]])
        C = voc.counts(tok_c[f], nC)
        Q = voc.counts(tok_q[f], nQ)
        bg = np.asarray(C.sum(axis=0)).ravel()
        sig[f"lm_{f}"] = lm_scores(Q, C, bg, voc, CFG.lm_alpha.get(f, 20.0), vsize[f]).astype(np.float32)
        df = np.asarray((C > 0).sum(axis=0)).ravel()
        sig[f"tfidf_{f}"] = tfidf_scores(Q, C, df, nC).astype(np.float32)
        del C, Q, voc
    cdoc, cX = sty_c
    qdoc, qX = sty_q
    mu, sd, W = fit_lda(cX, cdoc, CFG.lda_dim)
    sig["style"] = cosine(doc_mean(qdoc, ((qX - mu) / sd) @ W, nQ), doc_mean(cdoc, ((cX - mu) / sd) @ W, nC)).astype(np.float32)
    sig["style_raw"] = cosine(doc_mean(qdoc, (qX - mu) / sd, nQ), doc_mean(cdoc, (cX - mu) / sd, nC)).astype(np.float32)
    Z = {k: zrows(v).astype(np.float32) for k, v in sig.items()}
    del sig
    log("相似度完成", sorted(Z))

    a0, a1 = spans["ctrl"]
    n_ctrl = a1 - a0
    rows = np.arange(n_ctrl)

    def fused(w: dict, lo: int, hi: int) -> np.ndarray:
        S = np.zeros((hi - lo, nC), np.float32)
        for k, x in w.items():
            if x:
                S += np.float32(x) * Z[k][lo:hi]
        return S

    def acc(w, idx):
        return float((fused(w, a0, a1)[idx].argmax(1) == ctrl[idx]).mean())

    # ---- 權重：競賽一調好的那組；另外用對照組的一半再調一次，在另一半上確認
    half = rng.permutation(n_ctrl)
    iA, iB = half[: n_ctrl // 2], half[n_ctrl // 2:]
    w_def = dict(CFG.weights)
    single = {k: round(acc({k: 1.0}, rows), 4) for k in sorted(Z)}
    log("單一訊號的正對照第一名命中率", single)
    w = {k: w_def.get(k, 0.0) for k in sorted(Z)}
    best = acc(w, iA)
    for _ in range(2):
        for k in sorted(Z):
            for x in (0.0, 0.25, 0.5, 1.0, 2.0, 4.0):
                if x == w[k]:
                    continue
                trial = {**w, k: x}
                s = acc(trial, iA)
                if s > best + 1e-9:
                    best, w = s, trial
    w_tuned = {k: v for k, v in w.items() if v}
    log(f"競賽一權重：對照 A 半 {acc(w_def, iA):.4f}、B 半 {acc(w_def, iB):.4f}｜重新調過：A 半 {best:.4f}、B 半 {acc(w_tuned, iB):.4f}", w_tuned)

    rep = {"n_train_players": npl, "n_ctrl": int(n_ctrl), "canon": bool(A.canon), "first_move_quadrants": quad,
           "single_signal_top1": single, "weights_task1": w_def, "weights_tuned": w_tuned,
           "test_question_sizes": {"min": int(tsize.min()), "max": int(tsize.max()), "mean": float(tsize.mean())}, "by_weights": {}}
    save = {"ctrl": ctrl, "ctrl_qsize": q_size, "ctrl_left": left[ctrl], "ctrl_half_B": iB}

    def stats(S, exclude=None):
        S = S.copy()
        if exclude is not None:
            S[np.arange(len(S)), exclude] = -np.inf
        part = np.partition(S, -2, axis=1)
        return part[:, -1], part[:, -1] - part[:, -2], S.argmax(1)

    for wname, ww, idx in (("task1", w_def, rows), ("tuned", w_tuned, iB)):
        Sc = fused(ww, a0, a1)
        top_p, mar_p, arg_p = stats(Sc)
        top_n, mar_n, arg_n = stats(Sc, ctrl)
        hit = arg_p == ctrl
        r = {"ctrl_used": int(len(idx)), "pos_top1": float(hit[idx].mean()),
             "pos_top1_by_qsize": {f"{lo}-{hi}": [float(hit[idx][(q_size[idx] >= lo) & (q_size[idx] <= hi)].mean()), int(((q_size[idx] >= lo) & (q_size[idx] <= hi)).sum())]
                                   for lo, hi in ((1, 7), (8, 12), (13, 16), (17, 20))},
             "pos_top1_by_left": {f"{lo}-{hi}": [float(hit[idx][(left[ctrl][idx] >= lo) & (left[ctrl][idx] <= hi)].mean()), int(((left[ctrl][idx] >= lo) & (left[ctrl][idx] <= hi)).sum())]
                                  for lo, hi in ((5, 19), (20, 49), (50, 199), (200, 99999))}}
        qs = [50, 90, 99]
        r["pos_margin_q"] = np.percentile(mar_p[idx], qs).round(3).tolist()
        r["neg_margin_q"] = np.percentile(mar_n[idx], qs).round(3).tolist()
        r["pos_top_q"] = np.percentile(top_p[idx], qs).round(3).tolist()
        r["neg_top_q"] = np.percentile(top_n[idx], qs).round(3).tolist()
        log(f"[{wname}] 正對照第一名 = 本人：{r['pos_top1']:.4f}（{len(idx)} 題）依題目盤數 {r['pos_top1_by_qsize']}｜依候選庫剩幾盤 {r['pos_top1_by_left']}")
        log(f"[{wname}] 第一、二名的差（50/90/99%）：正對照 {r['pos_margin_q']}、負對照 {r['neg_margin_q']}")
        save.update({f"{wname}_ctrl_pos_top": top_p, f"{wname}_ctrl_pos_margin": mar_p, f"{wname}_ctrl_pos_arg": arg_p,
                     f"{wname}_ctrl_neg_top": top_n, f"{wname}_ctrl_neg_margin": mar_n, f"{wname}_ctrl_neg_arg": arg_n})
        for d in A.tests:
            lo, hi = spans[d.name]
            top_t, mar_t, arg_t = stats(fused(ww, lo, hi))
            t = {"margin_q": np.percentile(mar_t, qs).round(3).tolist(), "top_q": np.percentile(top_t, qs).round(3).tolist(),
                 "unique_top": int(len(np.unique(arg_t))), "n": int(hi - lo), "pi": {}}
            for stat, vp, vn, vt in (("margin", mar_p[idx], mar_n[idx], mar_t), ("top", top_p[idx], top_n[idx], top_t)):
                for pq in (90, 95, 99):
                    thr = np.percentile(vn, pq)
                    fp, fn, ft = float((vp > thr).mean()), float((vn > thr).mean()), float((vt > thr).mean())
                    pi = (ft - fn) / max(fp - fn, 1e-9)
                    se = np.sqrt(ft * (1 - ft) / len(vt) + fn * (1 - fn) / len(vn)) / max(fp - fn, 1e-9)
                    t["pi"][f"{stat}>neg{pq}"] = {"pos": round(fp, 4), "neg": round(fn, 4), "test": round(ft, 4), "pi": round(pi, 4), "se": round(float(se), 4)}
            r[d.name] = t
            log(f"[{wname}] {d.name}：差的分位數 {t['margin_q']}｜第一名不重複的候選人 {t['unique_top']}/{t['n']}")
            for k, v in t["pi"].items():
                log(f"      {k:14s} 正對照 {v['pos']:.3f} 負對照 {v['neg']:.3f} 測試 {v['test']:.3f} → 重疊比例 π ≈ {v['pi']:+.3f} ± {v['se']:.3f}")
            save.update({f"{wname}_{d.name}_top": top_t, f"{wname}_{d.name}_margin": mar_t, f"{wname}_{d.name}_arg": arg_t})
        rep["by_weights"][wname] = r

    A.out.mkdir(parents=True, exist_ok=True)
    (A.out / "player_overlap_v2.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1), encoding="utf-8")
    np.savez_compressed(A.out / "player_overlap_v2.npz", **save)
    log(f"完成 → {A.out}")


if __name__ == "__main__":
    main()
