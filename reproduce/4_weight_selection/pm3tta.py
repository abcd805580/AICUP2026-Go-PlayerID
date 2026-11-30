"""研究（11/23）：個人化落子模型（kpers3_r01 → PM3）推論時做 8 向對稱平均（TTA），對 v2026-11-23 有沒有進步？

為什麼：PM3 的選項特徵來自兩個主幹（競賽二 r09、盤面認人 cnnid_r05），兩個訓練時都有隨機轉向（d4），
推論卻只看原方向；cnnid_r05 的認人向量改成 8 向平均後，全新 8 池 +0.0052（v2026-11-23 採用）。
這裡不重練任何東西（r09、cnnid_r05 主幹、kpers3_r01 的選項特徵 head 全部凍結），只改推論：
  * 每一手的 17 個選項（實際那手＋一般人前 16 名）照原本，在原方向決定（和 PM3 完全同一組選項）；
  * 把盤面轉 8 個方向各算一次：兩個主幹的那一格、10 個等級的 log 機率 → head → φ_s；一般人的 log 機率 b_s；
    選項那一格跟著轉（同一個交叉點）；
  * φ = 8 個 φ_s 的平均、b = 8 個 b_s 的平均；之後（每位候選擬偏好 z、λ 選法、分數）和 PM3 完全相同（src.task1_kpers.pm_scores）。
  * 同一次也存下「只看原方向」的 φ_0、b_0 → PM3 重算一次，應該和 Drive 上的 PM3 幾乎一樣（檢查這支程式沒寫錯）。

事先定好（看結果之前）：
  決定一：基準 = v2026-11-23（F + 10·SK + E + C + 2·SET + 2·DISC + 8·PM3；C／SET／DISC = eval_cnn5tta_s10）。
          候選 = 把 8·PM3 換成 w·PM3t，w ∈ {6, 8, 10, 12, 14, 16} 只用原本 4 池挑（四池平均最高）；
          挑到的在全新 8 池逐題配對對基準 > 2 個標準誤才採用。參考：原本 4 池誠實估計（三池挑、第四池計分）、12 池。
  決定二：在決定一的結果上（採用就是 w·PM3t，否則 v2026-11-23），C、SET、DISC 的權重各在 {1, 2, 3} 重挑（27 組，含現在的 1／2／2），
          只用原本 4 池挑；挑到的在全新 8 池對決定一的結果 > 2 個標準誤才採用。
結果：<PROJ>/task1_embed/pm3tta_decision.json。

用法（Colab GPU，程式碼資料夾 = v2026-11-19b 共用＋v2026-11-23 競賽一；/content/data/train 已準備好）：
  python pm3tta.py <PROJ> feats      # 保留玩家 17,282 盤每一手（A100 約 20 分、L4 約 1 小時）→ /content/pm3tta
  python pm3tta.py <PROJ> pools      # 12 池的 PM3t、PM3（原方向重算）→ <PROJ>/task1_kpers/pm3tta/
  python pm3tta.py <PROJ> comb       # 決定一、決定二（CPU 幾秒）
"""
import json
import math
import os
import sys
import time
from itertools import product

import numpy as np

PROJ, MODE = sys.argv[1], sys.argv[2]
DATA = os.environ.get("KP_DATA", "/content/data/train")
R09 = f"{PROJ}/checkpoints/r09_policy_ch192_b10_k8_sym8_180k_ho80/last.pt"
CNN = f"{PROJ}/checkpoints_task1/cnnid_r05/last.pt"
HEAD = f"{PROJ}/checkpoints_task1/kpers3_r01/last.pt"
HOLD_G = f"{PROJ}/task1_embed/r09_holdout_games.npy"
LOC = os.environ.get("KP_LOCAL", "/content/pm3tta")
OUT = f"{PROJ}/task1_kpers/pm3tta"
K = f"{PROJ}/task1_kprof"
KE = f"{PROJ}/task1_embset"
POOLS = {"orig": f"{K}/probe_pools.json", "n91": f"{KE}/newpools_pools.json", "n92": f"{K}/newpools2_pools.json"}
NAMES = [(t, i) for t in ("orig", "n91", "n92") for i in range(4)]
SYMS = 8


def score(S, t):
    r = (S > S[np.arange(len(t)), t][:, None]).sum(1) + 1
    return np.where(r <= 5, np.exp(-(r - 1.0)), 0.0)


# ------------------------------------------------------------------------------------------------ feats
if MODE == "feats":
    import torch
    import torch.nn.functional as F
    sys.path.insert(0, os.getcwd())
    from src import task1_kpers as kp
    from src.infer_utils import sym_torch
    from src.rank_model import EMPTY_PLANE, MOVE_PLANE

    os.makedirs(LOC, exist_ok=True)
    fz = kp.Featurizer(R09, workers=min(12, os.cpu_count() or 4), id_ckpt=CNN)
    dev = fz.dev
    head, hstep = kp.Head.load(HEAD, dev)
    print(f"r09 + 認人主幹 cnnid_r05 + 選項特徵 kpers3_r01（step {hstep}）；{SYMS} 向；{dev}", flush=True)
    H = W = 19
    grid = torch.arange(H * W, device=dev).view(1, 1, H, W)
    PERM = []
    for s in range(SYMS):
        g = sym_torch(grid, s).flatten()          # g[轉之後的位置] = 原本的位置
        p = torch.empty_like(g)
        p[g] = torch.arange(H * W, device=dev)    # p[原本的位置] = 轉之後的位置
        PERM.append(p)

    def maps(xs):
        """轉過的盤面 → h (N, 384, 361)、lp (N, 10, 361)、lb (N, 361)（和 Featurizer.core 相同的算法）。"""
        with torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
            h = fz.net.trunk(fz.net.stem(xs))
            pol = fz.net.policy(h)
            h2 = fz.idn.trunk(fz.idn.stem(xs))
        h = torch.cat([h.float(), h2.float()], 1).flatten(2)
        empty = xs[:, EMPTY_PLANE].flatten(1) > 0.5
        lp = F.log_softmax(pol.float().flatten(2).masked_fill(~empty[:, None, :], -1e9), -1)
        lb = (torch.logsumexp(lp, 1) - math.log(lp.shape[1])).masked_fill(~empty, -1e9)
        return h, lp, lb

    def phi_b(h, lp, lb, A):
        hA = h.gather(2, A[:, None, :].expand(-1, h.shape[1], -1)).transpose(1, 2)
        lpA = lp.gather(2, A[:, None, :].expand(-1, lp.shape[1], -1)).transpose(1, 2)
        lbA = lb.gather(1, A)
        ok = lbA > -1e8
        lv = (lpA - lbA[:, :, None]).clamp(-10, 10)
        phi = head.net(torch.cat([hA, lv], 2)) * ok[:, :, None]
        return phi, lbA.clamp(min=-60.0).masked_fill(~ok, -60.0)

    games = np.load(HOLD_G).astype(np.int64)
    rowmap = np.full(int(games.max()) + 1, -1, np.int64)
    rowmap[games] = np.arange(games.size)
    P0, B0, PT, BT, RW = [], [], [], [], []
    t0, n = time.time(), 0
    with torch.no_grad():
        for x, gid in fz.batches(DATA, games):
            idx = x[:, MOVE_PLANE].flatten(1).argmax(1)
            x_in = x.clone()
            x_in[:, MOVE_PLANE] = 0
            h, lp, lb = maps(x_in)
            k = min(kp.K_ALT, lb.shape[1] - 1)
            top = lb.scatter(1, idx[:, None], -1e9).topk(k, 1).indices
            A = torch.cat([idx[:, None], top], 1)            # 選項：原方向決定（和 PM3 同一組）
            phi0, b0 = phi_b(h, lp, lb, A)
            ps, bs = phi0.clone(), b0.clone()
            del h, lp, lb
            for s in range(1, SYMS):
                xs = sym_torch(x_in, s).contiguous(memory_format=torch.channels_last)
                h, lp, lb = maps(xs)
                p_, b_ = phi_b(h, lp, lb, PERM[s][A])
                ps += p_
                bs += b_
                del h, lp, lb, xs
            P0.append(phi0.half().cpu().numpy()); B0.append(b0.half().cpu().numpy())
            PT.append((ps / SYMS).half().cpu().numpy()); BT.append((bs / SYMS).half().cpu().numpy())
            RW.append(rowmap[gid].astype(np.int32))
            n += x.shape[0]
            if len(RW) % 100 == 0:
                print(f"  {n:,} 手（{time.time() - t0:.0f}s）", flush=True)
    RW = np.concatenate(RW)
    assert (RW >= 0).all() and (np.diff(RW) >= 0).all(), "盤序不對"
    for name, L in (("phi0", P0), ("b0", B0), ("phit", PT), ("bt", BT)):
        np.save(f"{LOC}/{name}.npy", np.concatenate(L))
    np.save(f"{LOC}/row.npy", RW)
    print(f"完成：{RW.size:,} 手；{time.time() - t0:.0f}s -> {LOC}", flush=True)
    sys.exit(0)


# ------------------------------------------------------------------------------------------------ pools
if MODE == "pools":
    sys.path.insert(0, os.getcwd())
    from src import task1_kpers as kp
    os.makedirs(OUT, exist_ok=True)
    RW = np.load(f"{LOC}/row.npy")
    f0 = (np.load(f"{LOC}/phi0.npy"), np.load(f"{LOC}/b0.npy"), RW)
    ft = (np.load(f"{LOC}/phit.npy"), np.load(f"{LOC}/bt.npy"), RW)
    for tag, i in NAMES:
        p = json.load(open(POOLS[tag]))[i]
        t0 = time.time()
        cs = [np.array(c) for c in p["cand_rows"]]; qs = [np.array(q) for q in p["q_rows"]]; t = np.array(p["q_true"])
        old = np.load(f"{PROJ}/task1_kpers/pm3/{tag}{i}.npz")["PM3"].astype(np.float64)
        print(f"{tag}{i}：", flush=True)
        S0, lam0, _ = kp.pm_scores(f0, f0, cs, qs)
        St, lamt, gt = kp.pm_scores(ft, ft, cs, qs)
        np.savez(f"{OUT}/{tag}{i}.npz", PM3t=St.astype(np.float32), PM30=S0.astype(np.float32), lam_t=lamt, lam_0=lam0,
                 gain_t=np.array([gt[l_] for l_ in kp.LAMS]))
        r = np.corrcoef(S0.ravel(), old.ravel())[0, 1]
        print(f"    單獨：Drive 上的 PM3 {score(old, t).mean():.4f}｜原方向重算 {score(S0, t).mean():.4f}（相關 {r:.4f}）｜"
              f"8 向 PM3t {score(St, t).mean():.4f}（{time.time() - t0:.0f}s）", flush=True)
    sys.exit(0)


# ------------------------------------------------------------------------------------------------ comb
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


def stat(x):
    return float(x.mean()), float(x.std() / np.sqrt(x.size))


def fmt(x):
    m, se = stat(x)
    return f"{m:+.4f} ± {se:.4f}（{m / se if se > 0 else 0:.1f} 個標準誤）"


if MODE == "comb":
    WS = (6, 8, 10, 12, 14, 16)
    GRID = list(product((1, 2, 3), repeat=3))           # (C, SET, DISC)
    M = []
    for tag, i in NAMES:
        p = json.load(open(POOLS[tag]))[i]
        d = base_mats(tag, i)
        a = np.load(f"{KE}/eval_cnn5tta_s10/{tag}{i}.npz")
        z = np.load(f"{OUT}/{tag}{i}.npz")
        M.append(dict(t=np.array(p["q_true"]), R=d["F"] + 10 * d["SK"] + d["E"],
                      C=a["Cp"].astype(np.float64), SET=a["SETp"].astype(np.float64), DISC=a["DISCp"].astype(np.float64),
                      PM3=np.load(f"{PROJ}/task1_kpers/pm3/{tag}{i}.npz")["PM3"].astype(np.float64),
                      PM30=z["PM30"].astype(np.float64), PM3t=z["PM3t"].astype(np.float64)))

    def fused(m, pm="PM3", w=8.0, wc=(1, 2, 2)):
        return score(m["R"] + wc[0] * m["C"] + wc[1] * m["SET"] + wc[2] * m["DISC"] + w * m[pm], m["t"])

    def gain(fa, fb, sel):
        return np.concatenate([fa(M[j]) - fb(M[j]) for j in sel])

    O4, F8, A12 = range(4), range(4, 12), range(12)
    out = {}
    base = lambda m: fused(m)
    print("單獨分數（每池）：" + "；".join(f"{tg}{i} PM3 {score(m['PM3'], m['t']).mean():.3f}→原方向重算 {score(m['PM30'], m['t']).mean():.3f}"
                                     f"→8 向 {score(m['PM3t'], m['t']).mean():.3f}" for (tg, i), m in zip(NAMES, M)), flush=True)
    print(f"v2026-11-23：原本 4 池 {np.mean([base(M[j]).mean() for j in O4]):.4f}、全新 8 池 {np.mean([base(M[j]).mean() for j in F8]):.4f}",
          flush=True)
    chk = gain(lambda m: fused(m, "PM30"), base, A12)
    print(f"檢查：PM3 換成原方向重算的 PM3（應該 ≈ 0）12 池 {fmt(chk)}", flush=True)
    out["check_pm30_vs_pm3_all12"] = stat(chk)

    # 決定一
    mean4 = {w: np.mean([fused(M[j], "PM3t", w).mean() for j in O4]) for w in WS}
    w1 = max(WS, key=lambda w: mean4[w])
    hon = []
    for j in O4:                                          # 三池挑、第四池計分
        others = [k for k in O4 if k != j]
        wj = max(WS, key=lambda w: np.mean([fused(M[k], "PM3t", w).mean() for k in others]))
        hon.append(fused(M[j], "PM3t", wj) - base(M[j]))
    hon = np.concatenate(hon)
    g8 = gain(lambda m: fused(m, "PM3t", w1), base, F8)
    m8, se8 = stat(g8)
    adopt1 = bool(se8 > 0 and m8 > 2 * se8)
    print("決定一（w·PM3t 取代 8·PM3）：各 w 的原本 4 池｜全新 8 池："
          + "、".join(f"{w}: {mean4[w]:.4f} | {np.mean([fused(M[j], 'PM3t', w).mean() for j in F8]):.4f}" for w in WS), flush=True)
    print(f"  原本 4 池挑 w={w1}；原本 4 池誠實估計 {fmt(hon)}；全新 8 池（主要）{fmt(g8)}；"
          f"12 池 {fmt(gain(lambda m: fused(m, 'PM3t', w1), base, A12))} → {'採用' if adopt1 else '不採用'}", flush=True)
    print("  參考 8·PM3t 各池：" + " ".join(f"{(fused(M[j], 'PM3t', 8) - base(M[j])).mean():+.4f}" for j in A12), flush=True)
    out["decision1"] = {"w_pick": w1, "orig4_mean": mean4, "orig4_honest": stat(hon), "fresh8": (m8, se8),
                        "all12": stat(gain(lambda m: fused(m, "PM3t", w1), base, A12)), "adopt": adopt1}

    # 決定二
    pm, w = ("PM3t", w1) if adopt1 else ("PM3", 8)
    ref = lambda m: fused(m, pm, w)
    m4 = {wc: np.mean([fused(M[j], pm, w, wc).mean() for j in O4]) for wc in GRID}
    wc2 = max(GRID, key=lambda wc: m4[wc])
    g8b = gain(lambda m: fused(m, pm, w, wc2), ref, F8)
    m8b, se8b = stat(g8b)
    adopt2 = bool(wc2 != (1, 2, 2) and se8b > 0 and m8b > 2 * se8b)
    top = sorted(GRID, key=lambda wc: -m4[wc])[:5]
    print(f"決定二（{w}·{pm} 上重挑 C／SET／DISC）：原本 4 池前 5 名 "
          + "、".join(f"{wc}: {m4[wc]:.4f}" for wc in top) + f"（現在 (1, 2, 2): {m4[(1, 2, 2)]:.4f}）", flush=True)
    print(f"  挑到 {wc2}；全新 8 池 {fmt(g8b)}；12 池 {fmt(gain(lambda m: fused(m, pm, w, wc2), ref, A12))} → "
          f"{'採用' if adopt2 else '不採用'}", flush=True)
    out["decision2"] = {"base": [pm, w], "pick": wc2, "orig4_mean_top5": {str(k): m4[k] for k in top},
                        "fresh8": (m8b, se8b), "adopt": adopt2}
    out["final"] = {"pm": pm, "w": w, "C_SET_DISC": list(wc2 if adopt2 else (1, 2, 2))}
    print(f"最後：{w}·{pm}、C／SET／DISC = {out['final']['C_SET_DISC']}", flush=True)
    with open(f"{PROJ}/task1_embed/pm3tta_decision.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1, default=float)
    print("->", f"{PROJ}/task1_embed/pm3tta_decision.json", flush=True)
    sys.exit(0)

raise SystemExit(f"不認得的模式 {MODE}（feats／pools／comb）")
