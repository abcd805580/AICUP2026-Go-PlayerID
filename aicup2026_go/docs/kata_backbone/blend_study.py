"""KataGo 主幹那個成員（k02）加進合併時該佔多少（2026-11-12）。只看、不寫 submission。

三段（配對差的 ± 都是按玩家算的標準誤）：
  A. 保留玩家（794 位，r09 和 k02 都沒看過他們）：r09 單獨、k02 單獨、兩個照 w 合併。
     人數是驗證玩家的 4 倍，用來回答「KataGo 主幹有沒有比從頭練的 CNN 多帶訊號」。
  B. 驗證玩家（198 位）：每個成員單獨、三個合併、三個 + k02（k02 佔 s，其餘三個平分 1 − s）；
     每一種都加上等級平移（平移照第 21 節在保留玩家上學，和 s 無關）。
  C. s 怎麼挑：在驗證玩家上按玩家分 5 折，用其他折的對數損失挑 s、套到沒參與的那一折，
     得到「s 是挑出來的」這件事本身的誠實分數；最後建議的 s = 全部驗證玩家對數損失最低的那個。
     s 只有一個數字，格點 0～1（1 = 只用 k02）。

  python docs/kata_backbone/blend_study.py \\
      --hold-r09 meta/r09/feats_holdout__r09.npz --choice-h meta/r10/meta_tied_choice.json \\
      --hold-k meta/k02/feats_holdout__k02.npz --choice-k meta/k02/meta_tied_choice.json \\
      --cnn meta/r06/meta_tied_choice.json meta/r06/feats_val__r06.npz \\
      --cnn meta/r10/meta_tied_choice.json meta/r10/feats_val__r10.npz \\
      --cnn meta/r10/meta_tied_choice.json meta/r11/feats_val__r11.npz \\
      --val-k meta/k02/feats_val__k02.npz --prev-shift meta/shift_r06_r10_r11/meta_shift_choice.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.meta_blend import blend, member_logits  # noqa: E402
from src.meta_shift import SCALARS, question_scalars, shift_bases  # noqa: E402
from src.meta_strength import apply, fit_theta, nll_of  # noqa: E402
from src.meta_tied import per_player_se, same_games, score  # noqa: E402
from src.rank_metric import make_questions  # noqa: E402

S_GRID = (0.0, 0.1, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--hold-r09", required=True, type=Path)
    ap.add_argument("--choice-h", required=True, type=Path, help="保留玩家上學的權重（r09 特徵用）")
    ap.add_argument("--hold-k", required=True, type=Path)
    ap.add_argument("--choice-k", required=True, type=Path)
    ap.add_argument("--cnn", nargs=2, action="append", required=True, metavar=("CHOICE_JSON", "VAL_FEATS"))
    ap.add_argument("--val-k", required=True, type=Path)
    ap.add_argument("--prev-shift", required=True, type=Path, help="現在交的那一份的 meta_shift_choice.json")
    ap.add_argument("--folds", type=int, default=5)
    a = ap.parse_args(argv)
    ld = lambda p: json.loads(Path(p).read_text(encoding="utf-8"))  # noqa: E731
    ch, ck, prev = ld(a.choice_h), ld(a.choice_k), ld(a.prev_shift)
    use = [SCALARS.index(x) for x in prev["pick"]["scalars"]]
    l2 = prev["pick"]["l2"]

    # ---------- A. 保留玩家 ----------
    z9, zk = np.load(a.hold_r09), np.load(a.hold_k)
    same_games(z9, zk, "保留玩家的特徵")
    yh, ph = z9["y"].astype(int), z9["player"]
    qh, labh, pqh = make_questions(ph, yh, 40, "test", seed=1)
    nh = np.array([len(q) for q in qh], float)
    L9, Lk = member_logits(ch, z9, qh), member_logits(ck, zk, qh)
    s9 = score(L9, labh)
    print(f"A. 保留玩家 {len(np.unique(ph))} 位 / {len(qh)} 題（合併權重就是在這批人身上學的，兩個模型同樣樂觀）")
    print(f"   {'k02 佔':>6s} {'分數':>7s} {'比 r09 單獨':>18s} {'對數損失':>8s}")
    for w in (0.0, 0.25, 0.5, 0.75, 1.0):
        L = blend([L9, Lk], [1 - w, w]) if 0 < w < 1 else (L9 if w == 0 else Lk)
        s = score(L, labh)
        print(f"   {w:6.2f} {s.mean():7.4f} {s.mean() - s9.mean():+9.4f} ± {per_player_se(s - s9, pqh):.4f} {nll_of(L, labh):8.4f}")
    # 平移：r09 上學的（現在交的做法）和 k02 自己學的，係數像不像
    w9 = fit_theta(L9, shift_bases(question_scalars([z9], qh), use), nh, labh, 0.0, l2)
    wk = fit_theta(Lk, shift_bases(question_scalars([zk], qh), use), nh, labh, 0.0, l2)
    print("   平移係數（同一組純量）r09 特徵上學的： " + " ".join(f"{SCALARS[i]}:{x:+.2f}" for i, x in zip(use, w9)))
    print("   平移係數（同一組純量）k02 特徵上學的： " + " ".join(f"{SCALARS[i]}:{x:+.2f}" for i, x in zip(use, wk)))

    # ---------- B. 驗證玩家 ----------
    cc = [ld(c) for c, _ in a.cnn]
    zc = [np.load(v) for _, v in a.cnn]
    zkv = np.load(a.val_k)
    for z in zc[1:] + [zkv]:
        same_games(zc[0], z, "驗證玩家的特徵")
    yv, pv = zc[0]["y"].astype(int), zc[0]["player"]
    if np.isin(np.unique(ph), np.unique(pv)).any():
        raise SystemExit("保留玩家和驗證玩家有重疊")
    qv, labv, pqv = make_questions(pv, yv, 80, "test", seed=int(zc[0]["seed"]) + 1009)
    nv = np.array([len(q) for q in qv], float)
    Lc = [member_logits(c, z, qv) for c, z in zip(cc, zc)]
    Lkv = member_logits(ck, zkv, qv)
    m = len(Lc)

    def shifted(L, zs, w):
        return apply(L, shift_bases(question_scalars(zs, qv), use), nv, 0.0, w)

    Lcur = shifted(blend(Lc, prev["weights"]), zc, np.asarray(prev["pick"]["w"], float))
    scur = score(Lcur, labv)
    print(f"\nB. 驗證玩家 {len(np.unique(pv))} 位 / {len(qv)} 題；現在交的（{m} 個合併 + 平移）= {scur.mean():.4f}")
    for i, L in enumerate(Lc):
        print(f"   CNN 成員 {i + 1} 單獨（沒平移）：{score(L, labv).mean():.4f}")
    sk = score(Lkv, labv)
    print(f"   k02 單獨（沒平移）：{sk.mean():.4f}；加平移（r09 上學的係數）：{score(shifted(Lkv, [zkv], w9), labv).mean():.4f}"
          f"、（k02 自己學的係數）：{score(shifted(Lkv, [zkv], wk), labv).mean():.4f}")
    print(f"   {'k02 佔 s':>8s} {'沒平移':>7s} {'加平移':>7s} {'比現在交的':>18s} {'對數損失':>8s}")
    Ls, nlls = {}, {}
    for s in S_GRID:
        Lb = Lkv if s >= 1 else (blend(Lc + [Lkv], [(1 - s) / m] * m + [s]) if s > 0 else blend(Lc, [1] * m))
        Lx = shifted(Lb, [zkv] if s >= 1 else (zc + [zkv] if s > 0 else zc), w9)
        sx = score(Lx, labv)
        Ls[s], nlls[s] = Lx, nll_of(Lx, labv)
        print(f"   {s:8.2f} {score(Lb, labv).mean():7.4f} {sx.mean():7.4f} {sx.mean() - scur.mean():+9.4f} ± {per_player_se(sx - scur, pqv):.4f} {nlls[s]:8.4f}"
              + ("   ← 四個各 1/4" if s == 0.25 else ""))

    # ---------- C. s 用驗證玩家挑：按玩家分折的誠實分數 ----------
    up = np.unique(pqv)
    f = {p: i % a.folds for i, p in enumerate(np.random.default_rng(0).permutation(up))}
    fold = np.array([f[p] for p in pqv])
    Lcv, picks = np.zeros_like(Lcur), []
    for k in range(a.folds):
        tr, te = fold != k, fold == k
        s_best = min(S_GRID, key=lambda s: nll_of(Ls[s][tr], labv[tr]))
        picks.append(s_best)
        Lcv[te] = Ls[s_best][te]
    scv = score(Lcv, labv)
    s_all = min(S_GRID, key=lambda s: nlls[s])
    print(f"\nC. s 用其他折的對數損失挑（各折挑到 {picks}）：誠實分數 {scv.mean():.4f}，比現在交的 {scv.mean() - scur.mean():+.4f} ± {per_player_se(scv - scur, pqv):.4f}")
    print(f"   全部驗證玩家對數損失最低的 s = {s_all}（分數 {score(Ls[s_all], labv).mean():.4f}）")
    print("   → " + ("只用 k02 一個成員" if s_all >= 1 else f"meta_shift 的 --weights：{' '.join(['1'] * m)} {m * s_all / (1 - s_all):.3g}"))


if __name__ == "__main__":
    main()
