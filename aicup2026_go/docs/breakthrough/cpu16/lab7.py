"""11/18 實驗 1、3（只用 CPU）：保留＋驗證玩家合併（985 位）、整條流程都在折內學的 5 折比較。

整條流程（和 A 一樣）：每個主幹的每盤合併權重（meta_tied，沿用 A 挑到的證據種類與 β，權重在折內重學）
→ 四主幹每盤 T/O 平均 → 階層模型（--robust）→ 等級平移（7 個純量）→ 貝氏決策。
外部建議報告指出：A 的保留玩家 5 折裡，每盤權重和平移是在全部保留玩家上學的（略偏樂觀）；這裡全部在折內學。

配方（同一組折、同一批測試題，配對比較）：
  R0     A 的配方：每位訓練玩家抽 40 題
  R0s    學習曲線：只用 3/5 的玩家學（和 R0 的 4/5 比，估計「多 25% 玩家」的好處）
  R1     每位訓練玩家抽 120 題（抽題的雜訊小一點）
  R0c    R0 再用平滑的期望得分微調溫度與 10 個截距（實驗 3）
"""
import json
import sys
import time

import numpy as np
import torch

sys.path.insert(0, ".")
from src.meta_matchmaking import K, fit_model, logits, pack, player_folds, sub  # noqa: E402
from src.meta_shift import SCALARS, game_scalars, shift_bases  # noqa: E402
from src.meta_strength import apply, fit_theta  # noqa: E402
from src.meta_tied import channels, fit_weights, per_player_se, question_tensor, score  # noqa: E402
from src.rank_metric import NEIGHBOR_CREDIT, make_questions  # noqa: E402

torch.set_num_threads(2)
S = "scratch"
BK = {"k02": "k02_kata_b18_ft_ho80", "k03": "k03_kata_b18_ft2_ho80", "k04": "k04_kata_b18_ft_s2_ho80", "k06": "k06_kata_b18_both_ho80"}
USE = list(range(len(SCALARS)))


def load_pool():
    """每個主幹：保留＋驗證的 F（盤, 10, 18，已除以 A 的 std）、選到的通道；共用：玩家、標籤、讓先、平移純量。"""
    mem = []
    base = None
    for k, name in BK.items():
        ch = json.load(open(f"{S}/{k}/mk/meta_tied_choice.json"))
        zs = [np.load(f"{S}/{k}/feats_{t}__{name}.npz") for t in ("holdout", "val")]
        Fs, cn = zip(*[channels(z) for z in zs])
        F = np.concatenate(Fs) / np.asarray(ch["std"])
        w = ch["best"]["weights"]
        mem.append(dict(F=F, cn=list(cn[0]), use=[list(cn[0]).index(c) for c in w], beta=ch["best"]["beta"],
                        G=np.concatenate([game_scalars(z) for z in zs])))
        if base is None:
            names = [str(n) for n in zs[0]["names"]]
            X = np.concatenate([np.asarray(z["X"], np.float64) for z in zs])
            hd = (X[:, names.index("hd1")] > 0.5) * np.where(X[:, names.index("black")] > 0.5, 1.0, -1.0)
            base = dict(player=np.concatenate([z["player"] for z in zs]), y=np.concatenate([z["y"] for z in zs]).astype(int),
                        hd=hd, src=np.concatenate([np.full(len(z["y"]), i) for i, z in enumerate(zs)]))
        else:
            assert np.array_equal(np.concatenate([z["player"] for z in zs]), base["player"])
    assert not np.isin(np.unique(base["player"][base["src"] == 0]), base["player"][base["src"] == 1]).any()
    return mem, base


def qset(base, per, seed, players=None):
    pl, y = base["player"].copy(), base["y"]
    if players is not None:
        pl = np.where(np.isin(pl, players), pl, -1)              # make_questions 跳過 pid < 0
    qs, lab, pq = make_questions(pl, y, per, "test", seed=seed)
    return qs, lab, pq


def per_game_TO(mem, ws):
    T = np.mean([sum(w[j] * m["F"][:, :, m["use"][j]] for j in range(len(w)) if m["cn"][m["use"][j]].startswith("t_"))
                 for m, w in zip(mem, ws)], 0)
    O = np.mean([sum(w[j] * m["F"][:, :, m["use"][j]] for j in range(len(w)) if m["cn"][m["use"][j]].startswith("o_"))
                 for m, w in zip(mem, ws)], 0)
    return T, O


def qscalars(mem, qs):
    return np.mean([np.stack([np.nanmean(m["G"][q], 0) for q in qs]) for m in mem], 0)


def smooth_score_calib(L, lab, kappa=0.03, l2=1e-2):
    """實驗 3：L' = s·L + b，最大化平滑後的期望得分（決策 = softmax(U/κ)，U(a) = Σ_y p(y)·分數(a, y)）。"""
    Lt = torch.tensor(L, dtype=torch.float64)
    y = torch.tensor(lab)
    idx = torch.arange(K, dtype=torch.float64)
    D = (idx[:, None] - idx[None, :]).abs()
    Smat = torch.where(D == 0, 1.0, torch.where(D == 1, NEIGHBOR_CREDIT, 0.0)).double()       # [a, y]
    log_s = torch.zeros((), dtype=torch.float64, requires_grad=True)
    b = torch.zeros(K, dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([log_s, b], max_iter=200, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        p = torch.softmax(torch.exp(log_s) * Lt + b, -1)
        U = p @ Smat.T                                             # (題, a)
        d = torch.softmax(U / kappa, -1)
        got = (d * Smat[:, y].T).sum(-1).mean()
        loss = -got + l2 * (log_s ** 2 + (b ** 2).sum())
        loss.backward()
        return loss

    opt.step(closure)
    return float(torch.exp(log_s)), b.detach().numpy()


def run_fold(mem, base, tr_players, te_q, per=40, seeds=(1,), calib=False):
    """在 tr_players 上學整條流程，回傳測試題的 log 機率（平移後）。seeds 多個 = 各自抽題後把題目合在一起學。"""
    qs, lab = [], []
    for sd in seeds:
        q, l, _ = qset(base, per, sd, tr_players)
        qs += q
        lab.append(l)
    lab = np.concatenate(lab)
    n = np.array([len(q) for q in qs], float)
    ws = []
    for m in mem:
        Fq = question_tensor(m["F"], qs)
        ws.append(fit_weights(Fq, lab, n, m["use"], m["beta"], 0.001))
    T, O = per_game_TO(mem, ws)
    d_tr = pack(T, O, base["hd"], qs)
    mm = fit_model(d_tr, lab, robust=True)
    Ltr = logits(mm, d_tr)
    Btr = shift_bases(qscalars(mem, qs), USE)
    th = fit_theta(Ltr, Btr, n, lab, 0.0, 0.01)
    qt, labt = te_q
    nt = np.array([len(q) for q in qt], float)
    Lte = apply(logits(mm, pack(T, O, base["hd"], qt)), shift_bases(qscalars(mem, qt), USE), nt, 0.0, th)
    out = {"L": Lte, "params": mm.params()}
    if calib:
        s, b = smooth_score_calib(apply(Ltr, Btr, n, 0.0, th), lab)
        out["Lc"] = s * Lte + b
        out["calib"] = (s, b.round(3).tolist())
    return out


def main(which):
    t0 = time.time()
    mem, base = load_pool()
    qt_all, labt_all, pqt_all = qset(base, 80, 2)               # 測試題：每位 80 題（和學的那批不同種子）
    up = np.unique(pqt_all)
    fold_of = dict(zip(up, player_folds(up, 5)))
    pf = np.array([fold_of[p] for p in pqt_all])
    print(f"玩家 {len(up)} 位（保留 {len(np.unique(base['player'][base['src'] == 0]))}、驗證 {len(np.unique(base['player'][base['src'] == 1]))}）"
          f"，測試題 {len(qt_all)}  [{time.time() - t0:.0f}s]", flush=True)
    res = {r: np.zeros(len(qt_all)) for r in which}
    if "R0c" in which:
        res["R0c_base"] = np.zeros(len(qt_all))
    allp = np.unique(base["player"])
    for k in range(5):
        te = np.nonzero(pf == k)[0]
        tr_players = np.array([p for p in allp if fold_of.get(p, -1) != k])
        te_q = ([qt_all[i] for i in te], labt_all[te])
        for r in which:
            t1 = time.time()
            if r == "R0":
                o = run_fold(mem, base, tr_players, te_q)
            elif r == "R0s":                                    # 只用 3/5 的玩家（訓練折裡再拿掉一折）
                drop = (k + 1) % 5
                o = run_fold(mem, base, np.array([p for p in tr_players if fold_of.get(p, -1) != drop]), te_q)
            elif r == "R1":
                o = run_fold(mem, base, tr_players, te_q, per=40, seeds=(1, 11, 21))
            elif r == "R0c":
                o = run_fold(mem, base, tr_players, te_q, calib=True)
                res["R0c_base"][te] = score(o["L"], te_q[1])
                print(f"    校準 s={o['calib'][0]:.3f} b={o['calib'][1]}", flush=True)
                o = {"L": o["Lc"], "params": o["params"]}
            res[r][te] = score(o["L"], te_q[1])
            print(f"  折 {k} {r:4s} {res[r][te].mean():.4f}  ε={o['params'].get('eps_o', 0):.2f} σ_m={o['params']['sigma_m']:.2f}"
                  f"  [{time.time() - t1:.0f}s]", flush=True)
    src_q = np.array([base["src"][q[0]] for q in qt_all])
    ref = "R0" if "R0" in which else which[0]
    for r in res:
        line = f"{r:9s} 全部 {res[r].mean():.4f}  保留 {res[r][src_q == 0].mean():.4f}  驗證 {res[r][src_q == 1].mean():.4f}"
        if r != ref and ref in res:
            dd = res[r] - res[ref]
            line += f" | 對 {ref} {dd.mean():+.4f} ± {per_player_se(dd, pqt_all):.4f}（保留 {dd[src_q == 0].mean():+.4f}、驗證 {dd[src_q == 1].mean():+.4f}）"
        print(line, flush=True)
    if "R0c" in which:
        dd = res["R0c"] - res["R0c_base"]
        print(f"實驗 3（同一折、同一個模型，校準前後）：{dd.mean():+.4f} ± {per_player_se(dd, pqt_all):.4f}", flush=True)
    np.savez(f"lab7_{'_'.join(which)}.npz", src=src_q, players=pqt_all, **res)
    print(f"完成 [{time.time() - t0:.0f}s]", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:] or ["R0", "R0s", "R1", "R0c"])
