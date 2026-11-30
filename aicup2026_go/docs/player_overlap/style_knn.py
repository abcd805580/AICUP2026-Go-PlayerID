"""棋風鄰居的等級：沒看過的玩家，棋風最像的那些「訓練玩家」是什麼等級？

動機（11/10）：CNN 對沒看過的玩家有固定偏差。假說是 CNN 記住了訓練玩家的棋風，
新玩家「像誰」就被判成誰的等級。這支程式用競賽一的指紋直接算「棋風最像的訓練玩家」，
把鄰居的等級存下來，回本機看它能不能解釋那個偏差、能不能當新的特徵。

候選人 = 訓練玩家扣掉查詢玩家（保留 794 位 + 驗證 198 位，r09 也沒看過他們）。
查詢 = 保留／驗證玩家（和特徵檔同一批棋）＋兩份測試題。

  python style_knn.py --code CODE --train /content/data/train --tests .../test_public .../test_private \
      --meta .../overlap/offset_export --out .../overlap/style_knn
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
ap.add_argument("--tests", type=Path, nargs="*", default=[])
ap.add_argument("--meta", type=Path, required=True, help="offset_export 資料夾（hold_meta.npz、val_meta.npz）")
ap.add_argument("--out", type=Path, required=True)
ap.add_argument("--topk", type=int, default=300)
ap.add_argument("--procs", type=int, default=0)
A = ap.parse_args()
sys.path.insert(0, str(A.code))

from src.go_board import STRIDE  # noqa: E402
from src.task1_fingerprint import (REL_BINS, TOKEN_FAMILIES, FPConfig, Games, Vocab, cosine, doc_mean,  # noqa: E402
                                   extract_docs, fit_lda, lm_scores, tfidf_scores)
from src.task1_sim import zrows  # noqa: E402

T0 = time.time()
CFG = FPConfig()
W_TASK1 = dict(CFG.weights)
W_TUNED = {"lm_o1": 1.0, "lm_o2": 0.5, "lm_o3": 1.0, "style": 1.0, "tfidf_o1": 0.5}   # player_overlap_v2 在對照組上調的
VARIANTS = {"task1": W_TASK1, "tuned": W_TUNED, "open": {"lm_o1": 1.0, "lm_o2": 1.0, "lm_o3": 1.0},
            "style": {"style": 1.0}, "abs_rel": {"lm_abs": 1.0, "lm_rel": 1.0}}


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
    games = Games(roots[0]) if len(roots) == 1 else Multi(roots)
    return extract_docs(games, docs, (0, None), n_open, False, None, 0, False)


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


def main():
    procs = A.procs or max(1, (os.cpu_count() or 2))
    tr = Games(A.train)
    sid = np.asarray(tr.set_id).astype(np.int64)
    lab_g = np.load(A.train / "labels.npy").astype(np.int64)
    npl = int(sid.max()) + 1
    plab = np.zeros(npl, np.int64)
    plab[sid] = lab_g
    cnt = np.bincount(sid, minlength=npl)
    # 查詢玩家（保留＋驗證）：和特徵檔同一批棋
    q_docs, q_player, q_group = [], [], []
    for tag in ("hold", "val"):
        m = np.load(A.meta / f"{tag}_meta.npz")
        pl, gm = m["player"].astype(np.int64), m["games"].astype(np.int64)
        assert np.array_equal(sid[gm], pl), "meta 的棋譜編號和 packed 訓練集對不上"
        for p in np.unique(pl):
            q_docs.append(np.sort(gm[pl == p]))
            q_player.append(int(p))
            q_group.append(tag)
    q_player = np.array(q_player)
    n_known = len(q_docs)
    is_q = np.zeros(npl, bool)
    is_q[q_player] = True
    cand = np.nonzero(~is_q)[0]
    order = np.argsort(sid, kind="stable")
    starts = np.concatenate([[0], np.cumsum(cnt)])
    cand_docs = [order[starts[p]:starts[p + 1]] for p in cand]
    spans = {"known": (0, n_known)}
    base = tr.n
    for d in A.tests:
        t = Games(d)
        s = np.asarray(t.set_id).astype(np.int64)
        o = np.argsort(s, kind="stable")
        st = np.concatenate([[0], np.cumsum(np.bincount(s))])
        docs = [o[st[i]:st[i + 1]] + base for i in range(len(st) - 1)]
        spans[d.name] = (len(q_docs), len(q_docs) + len(docs))
        q_docs += docs
        base += t.n
    nC, nQ = len(cand_docs), len(q_docs)
    log(f"候選 {nC} 位（{sum(len(d) for d in cand_docs)} 盤）｜查詢：保留+驗證 {n_known} 位、測試 {nQ - n_known} 題｜{procs} 個行程")

    tok_c, sty_c = extract_par([A.train], cand_docs, procs)
    log("候選庫特徵完成")
    tok_q, sty_q = extract_par([A.train] + list(A.tests), q_docs, min(procs, 4))
    log("查詢特徵完成")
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
        del C, Q, voc
    cdoc, cX = sty_c
    qdoc, qX = sty_q
    mu, sd, W = fit_lda(cX, cdoc, CFG.lda_dim)
    sig["style"] = zrows(cosine(doc_mean(qdoc, ((qX - mu) / sd) @ W, nQ), doc_mean(cdoc, ((cX - mu) / sd) @ W, nC))).astype(np.float32)
    sig["style_raw"] = zrows(cosine(doc_mean(qdoc, (qX - mu) / sd, nQ), doc_mean(cdoc, (cX - mu) / sd, nC))).astype(np.float32)
    log("相似度完成")

    clab = plab[cand]
    K = min(A.topk, nC)
    save = {"cand": cand, "cand_label": clab, "cand_games": cnt[cand], "q_player": q_player, "q_group": np.array(q_group),
            "q_label": plab[q_player], "q_games": np.array([len(d) for d in q_docs])}
    for d in A.tests:
        save[f"keys_{d.name}"] = np.array(json.loads((d / "set_keys.json").read_text(encoding="utf-8")))
        save[f"span_{d.name}"] = np.array(spans[d.name])
    onehot = np.zeros((nC, 10), np.float32)
    onehot[np.arange(nC), clab] = 1
    for name, w in VARIANTS.items():
        S = np.zeros((nQ, nC), np.float32)
        for k, x in w.items():
            S += np.float32(x) * sig[k]
        top = np.argpartition(-S, K - 1, axis=1)[:, :K]
        sc = np.take_along_axis(S, top, axis=1)
        o = np.argsort(-sc, axis=1)
        top, sc = np.take_along_axis(top, o, axis=1), np.take_along_axis(sc, o, axis=1)
        save[f"{name}_top"] = top.astype(np.int32)          # 候選人索引（對 cand）
        save[f"{name}_score"] = sc.astype(np.float32)
        save[f"{name}_rowstd"] = S.std(1).astype(np.float32)
        # 全體候選人的軟性鄰居等級分布（幾個溫度）
        for tau in (0.5, 1.0, 2.0, 4.0):
            E = np.exp((S - S.max(1, keepdims=True)) / np.float32(tau))
            P = E @ onehot
            save[f"{name}_p_tau{tau}"] = (P / P.sum(1, keepdims=True)).astype(np.float32)
        # 快速看：保留+驗證玩家，鄰居平均等級和自己等級的相關
        P = save[f"{name}_p_tau1.0"][:n_known]
        nb = P @ np.arange(10)
        log(f"[{name}] 前 30 名鄰居平均等級 vs 自己的等級：相關 {np.corrcoef(clab[top[:n_known, :30]].mean(1), plab[q_player])[0, 1]:.3f}｜"
            f"軟性(τ=1) 相關 {np.corrcoef(nb, plab[q_player])[0, 1]:.3f}｜第一名鄰居同等級 {np.mean(clab[top[:n_known, 0]] == plab[q_player]):.3f}、差≤1 {np.mean(np.abs(clab[top[:n_known, 0]] - plab[q_player]) <= 1):.3f}")
    A.out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(A.out / "style_knn.npz", **save)
    log(f"完成 → {A.out}（{os.path.getsize(A.out / 'style_knn.npz') / 1e6:.1f} MB）")


if __name__ == "__main__":
    main()
