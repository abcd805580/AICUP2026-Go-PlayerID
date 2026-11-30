"""診斷：競賽二測試題的玩家，是不是也出現在「競賽一的候選庫／題目」或「競賽二的其他題目」裡（不同的棋）？

為什麼：競賽二每題只有 5～20 盤，盤數少造成的雜訊約值 0.03（同一位玩家用 22 盤出題 0.738、照測試分布 0.708）。
如果同一位玩家在競賽一的候選庫裡還有 100 盤，合起來看就能把這部分雜訊拿掉。
這裡只回答「有沒有重疊、大約多少」；不讀等級標籤、不產生 submission。

候選池（全部放在一起比）：
  t1cand   競賽一候選庫（public、private 各 400 位 × 100 盤）
  t1query  競賽一題目（各 400 題）
  t2test   競賽二測試題（各 400 題；自己那一題遮掉）
  ctrlA    對照：訓練玩家 N 位各 100 盤
  ctrlB    對照：同一批訓練玩家另外 5～20 盤（小文件）
查詢：對照玩家再另外留出的 5／10／15／20 盤，以及競賽二的 800 題。
  正對照（大）= 池裡有他的 ctrlA；正對照（小）= 只有 ctrlB；負對照 = 兩個都遮掉。

  python cross_task_overlap.py --code CODE --train /content/data/train --proj PROJ --out PROJ/overlap/cross_task
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from multiprocessing import Pool as MPool
from pathlib import Path

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--code", type=Path, required=True)
ap.add_argument("--train", type=Path, default=Path("/content/data/train"))
ap.add_argument("--proj", type=Path, required=True)
ap.add_argument("--t2", type=Path, nargs=2, default=[Path("/content/data/test_public"), Path("/content/data/test_private")])
ap.add_argument("--work", type=Path, default=Path("/content/data/t1"))
ap.add_argument("--out", type=Path, required=True)
ap.add_argument("--n-ctrl", type=int, default=600)
ap.add_argument("--ctrl-big", type=int, default=100, help="對照的大文件幾盤（競賽一候選庫是每人 100 盤）")
ap.add_argument("--sizes", type=int, nargs="+", default=[5, 10, 15, 20], help="題目／小文件的盤數")
ap.add_argument("--procs", type=int, default=0)
ap.add_argument("--seed", type=int, default=11)
A = ap.parse_args()
sys.path.insert(0, str(A.code))

from src.go_board import STRIDE  # noqa: E402
from src.task1_fingerprint import (REL_BINS, TOKEN_FAMILIES, FPConfig, Games, Vocab, cosine, doc_mean,  # noqa: E402
                                   extract_docs, fit_lda, lm_scores, tfidf_scores)
from src.task1_sim import zrows  # noqa: E402

T0 = time.time()
CFG = FPConfig()
W_TUNED = {"lm_o1": 1.0, "lm_o2": 0.5, "lm_o3": 1.0, "style": 1.0, "tfidf_o1": 0.5}
VARIANTS = {"task1": dict(CFG.weights), "tuned": W_TUNED}


def log(*a):
    print(f"[{time.time() - T0:6.0f}s]", *a, flush=True)


class Multi:
    def __init__(self, roots):
        self.parts = [Games(r) for r in roots]
        self.base = np.cumsum([0] + [g.n for g in self.parts])
        self.tcolor = np.concatenate([g.tcolor for g in self.parts])
        self.n = int(self.base[-1])

    def mv(self, g: int) -> np.ndarray:
        i = int(np.searchsorted(self.base, g, side="right") - 1)
        return self.parts[i].mv(g - int(self.base[i]))


def _work(job):
    roots, docs, n_open = job
    return extract_docs(Multi(roots), docs, (0, None), n_open, False, None, 0, False)


def extract_par(roots, docs, procs: int):
    sizes = np.array([len(d) for d in docs])
    n_chunks = max(1, min(len(docs), procs * 12))
    cut = np.searchsorted(np.cumsum(sizes), np.linspace(0, sizes.sum(), n_chunks + 1)[1:-1])
    bounds = np.unique(np.concatenate([[0], cut, [len(docs)]]))
    jobs = [(roots, docs[a:b], CFG.n_open) for a, b in zip(bounds[:-1], bounds[1:])]
    if procs > 1:
        with MPool(procs) as pool:
            res = pool.map(_work, jobs, chunksize=1)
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
    return {f: tuple(np.concatenate(x) for x in p) for f, p in tok.items()}, (np.concatenate(sdoc), np.concatenate(sX))


def docs_by_set(g: Games, base: int):
    s = np.asarray(g.set_id).astype(np.int64)
    o = np.argsort(s, kind="stable")
    st = np.concatenate([[0], np.cumsum(np.bincount(s))])
    return [o[st[i]:st[i + 1]] + base for i in range(len(st) - 1)]


def main():
    procs = A.procs or max(1, (os.cpu_count() or 2))
    rng = np.random.default_rng(A.seed)
    # ---- 競賽一的四個檔：Drive 上有打包好的就用，沒有就打包到本機
    from src.task1_submit import _pack, locate_tests
    found = locate_tests(A.proj / "raw_official" / "tests")
    t1 = {}
    for (kind, split), csvp in sorted(found.items()):
        name = f"task1_{'cand' if kind == 'cand' else 'query'}_{split}"
        d = A.proj / "packed" / name
        if not (d / "moves.npy").exists():
            d = _pack(csvp, A.work / name)
        t1[(kind, split)] = d
    if len(t1) != 4:
        raise SystemExit(f"競賽一的測試檔只找到 {sorted(found)}")
    roots = [A.train] + [t1[k] for k in sorted(t1)] + list(A.t2)
    names = ["train"] + [f"t1{'cand' if k[0] == 'cand' else 'query'}_{k[1]}" for k in sorted(t1)] + [f"t2test_{d.name.split('_')[-1]}" for d in A.t2]
    G = [Games(r) for r in roots]
    base = np.cumsum([0] + [g.n for g in G])
    log("資料：", {n: (g.n, int(np.asarray(g.set_id).max()) + 1) for n, g in zip(names, G)})

    # ---- 對照玩家：盤數夠多的；100 盤（A）＋ 5～20 盤（B）＋ 5／10／15／20 盤（查詢），三份互不重複
    tr = G[0]
    sid = np.asarray(tr.set_id).astype(np.int64)
    cnt = np.bincount(sid)
    order = np.argsort(sid, kind="stable")
    starts = np.concatenate([[0], np.cumsum(cnt)])
    NB = A.ctrl_big
    ok = np.nonzero(cnt >= NB + 2 * max(A.sizes))[0]
    ctrl = rng.choice(ok, min(A.n_ctrl, ok.size), replace=False)
    docsA, docsB, q_ctrl, q_size = [], [], [], []
    for p in ctrl:
        g = rng.permutation(order[starts[p]:starts[p + 1]])
        nq, nb = int(rng.choice(A.sizes)), int(rng.choice(A.sizes))
        docsA.append(np.sort(g[:NB]))
        docsB.append(np.sort(g[NB:NB + nb]))
        q_ctrl.append(np.sort(g[NB + nb:NB + nb + nq]))
        q_size.append(nq)
    nK = len(ctrl)
    # ---- 候選池
    cand_docs, seg = list(docsA) + list(docsB), ["ctrlA"] * nK + ["ctrlB"] * nK
    for i, n in enumerate(names[1:], start=1):
        d = docs_by_set(G[i], int(base[i]))
        cand_docs += d
        seg += [n] * len(d)
    seg = np.array(seg)
    nC = len(cand_docs)
    t2_cols = {n: np.nonzero(seg == n)[0] for n in names if n.startswith("t2test")}
    # ---- 查詢：對照 + 競賽二兩份測試題
    q_docs = list(q_ctrl)
    spans = {"ctrl": (0, nK)}
    for n in t2_cols:
        i = names.index(n)
        d = docs_by_set(G[i], int(base[i]))
        spans[n] = (len(q_docs), len(q_docs) + len(d))
        q_docs += d
    nQ = len(q_docs)
    log(f"候選池 {nC} 份文件（{sum(len(d) for d in cand_docs)} 盤）：", {s: int((seg == s).sum()) for s in dict.fromkeys(seg.tolist())}, f"｜查詢 {nQ}｜{procs} 個行程")

    tok_c, sty_c = extract_par(roots, cand_docs, procs)
    tok_q, sty_q = extract_par(roots, q_docs, min(procs, 4))
    log("特徵完成")
    sig = {}
    vsize = {"o1": STRIDE, "o2": STRIDE, "o3": STRIDE, "abs": STRIDE, "rel": REL_BINS}
    for f in TOKEN_FAMILIES:
        voc = Vocab([tok_c[f], tok_q[f]])
        C = voc.counts(tok_c[f], nC)
        Q = voc.counts(tok_q[f], nQ)
        bg = np.asarray(C.sum(axis=0)).ravel()
        sig[f"lm_{f}"] = zrows(lm_scores(Q, C, bg, voc, CFG.lm_alpha.get(f, 20.0), vsize[f])).astype(np.float32)
        df = np.asarray((C > 0).sum(axis=0)).ravel()
        sig[f"tfidf_{f}"] = zrows(tfidf_scores(Q, C, df, nC)).astype(np.float32)
    cdoc, cX = sty_c
    qdoc, qX = sty_q
    mu, sd, W = fit_lda(cX, cdoc, CFG.lda_dim)
    sig["style"] = zrows(cosine(doc_mean(qdoc, ((qX - mu) / sd) @ W, nQ), doc_mean(cdoc, ((cX - mu) / sd) @ W, nC))).astype(np.float32)
    sig["style_raw"] = zrows(cosine(doc_mean(qdoc, (qX - mu) / sd, nQ), doc_mean(cdoc, (cX - mu) / sd, nC))).astype(np.float32)
    log("相似度完成")

    def stats(S):
        part = np.partition(S, -2, axis=1)
        return part[:, -1], part[:, -1] - part[:, -2], S.argmax(1)

    rep = {"pool": {s: int((seg == s).sum()) for s in dict.fromkeys(seg.tolist())}, "n_ctrl": nK, "by_weights": {}}
    save = {"seg": seg, "ctrl": ctrl, "ctrl_qsize": np.array(q_size)}
    rows = np.arange(nK)
    for wname, w in VARIANTS.items():
        S = np.zeros((nQ, nC), np.float32)
        for k, x in w.items():
            S += np.float32(x) * sig[k]
        Sc = S[:nK]
        big = Sc.copy(); big[rows, nK + rows] = -np.inf           # 只留 ctrlA（遮掉自己的 B）
        small = Sc.copy(); small[rows, rows] = -np.inf            # 只留 ctrlB
        neg = small.copy(); neg[rows, nK + rows] = -np.inf        # 兩個都遮
        tb, mb, ab = stats(big)
        ts, ms, as_ = stats(small)
        tn, mn, an = stats(neg)
        r = {"pos_big_top1": float((ab == rows).mean()), "pos_small_top1": float((as_ == nK + rows).mean()),
             "margin_q": {"pos_big": np.percentile(mb, [50, 90, 99]).round(3).tolist(),
                          "pos_small": np.percentile(ms, [50, 90, 99]).round(3).tolist(),
                          "neg": np.percentile(mn, [50, 90, 99]).round(3).tolist()},
             "neg_top_segment": {s: int((seg[an] == s).sum()) for s in dict.fromkeys(seg.tolist())}}
        log(f"[{wname}] 正對照第一名是本人：大文件（100 盤）{r['pos_big_top1']:.3f}、小文件（5～20 盤）{r['pos_small_top1']:.3f}")
        log(f"[{wname}] 第一、二名的差（50/90/99%）：正·大 {r['margin_q']['pos_big']}、正·小 {r['margin_q']['pos_small']}、負 {r['margin_q']['neg']}")
        thr = {pq: float(np.percentile(mn, pq)) for pq in (95, 99)}
        for n in t2_cols:
            lo, hi = spans[n]
            St = S[lo:hi].copy()
            St[np.arange(hi - lo), t2_cols[n]] = -np.inf           # 自己那一題
            tt, mt, at = stats(St)
            t = {"margin_q": np.percentile(mt, [50, 90, 99]).round(3).tolist(), "n": int(hi - lo), "above": {}}
            for pq, th in thr.items():
                hit = mt > th
                fb, fs, fn, ft = float((mb > th).mean()), float((ms > th).mean()), float((mn > th).mean()), float(hit.mean())
                t["above"][f"neg{pq}"] = {"pos_big": round(fb, 4), "pos_small": round(fs, 4), "neg": round(fn, 4), "test": round(ft, 4),
                                          "top_segment": {s: int((seg[at[hit]] == s).sum()) for s in dict.fromkeys(seg.tolist())}}
            r[n] = t
            log(f"[{wname}] {n}：差的分位數 {t['margin_q']}")
            for k, v in t["above"].items():
                log(f"      超過 {k}：正·大 {v['pos_big']:.3f} 正·小 {v['pos_small']:.3f} 負 {v['neg']:.3f} 測試 {v['test']:.3f}｜這些題的第一名落在 {v['top_segment']}")
            save.update({f"{wname}_{n}_margin": mt, f"{wname}_{n}_top": tt, f"{wname}_{n}_arg": at})
        save.update({f"{wname}_ctrl_big_margin": mb, f"{wname}_ctrl_small_margin": ms, f"{wname}_ctrl_neg_margin": mn})
        rep["by_weights"][wname] = r
    A.out.mkdir(parents=True, exist_ok=True)
    (A.out / "cross_task_overlap.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1), encoding="utf-8")
    np.savez_compressed(A.out / "cross_task_overlap.npz", **save)
    log(f"完成 → {A.out}")


if __name__ == "__main__":
    main()
