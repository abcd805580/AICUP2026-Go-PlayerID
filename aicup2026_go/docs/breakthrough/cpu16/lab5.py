"""11/18 實驗 G（外部建議報告第 5–7 頁）：對手證據有沒有「整個人共用」的偏移 u？只用 CPU。

G0：用 A 的設定（四主幹、robust）在保留玩家上擬合，再看每位玩家「兩半棋局」只用對手證據估的等級殘差是否一起偏高／偏低。
G1/G2/G3：把對手項改成 log Σ_u p(u) exp(Σ_g opp_g(r, u))，u 是整題共用、平移配對核中心；σ_u → 0 時回到 A。
評估和 lab.py 一樣：保留玩家 5 折（後處理平移在全保留玩家上學）＋驗證玩家配對比較。
"""
import json
import sys
import time

import numpy as np
import torch

import lab
import lab3
from lab import K, KYU_LEVELS, SHIFTS

torch.set_num_threads(2)
NAMES = ["k02", "k03", "k04", "k06"]


class MMU(torch.nn.Module):
    """production 的 robust 模型（src/meta_matchmaking.py, v2026-11-16b）＋可選的對手共用偏移 u。
    opts: u（0 不用；1 學 σ_u；或給 fix_su 固定）、ugrid（u 的格點）、eps（robust，預設開）。"""

    def __init__(self, opts, ch=None, cn=None):
        super().__init__()
        self.o = opts
        z = lambda v: torch.nn.Parameter(torch.tensor(float(v), dtype=torch.float64))  # noqa: E731
        self.log_tau_t, self.log_tau_o = z(-0.9), z(-0.6)
        self.log_sigma_b, self.log_sigma_m = z(0.3), z(-0.4)
        self.delta_kyu, self.delta_dan = z(0.35), z(0.9)
        self.logit_eps_o = z(-1.0)
        self.bias = torch.nn.Parameter(torch.zeros(K, dtype=torch.float64))
        if opts.get("u") == 1:
            self.log_sigma_u = z(np.log(opts.get("su0", 0.5)))
        self.ugrid = torch.tensor(opts.get("ugrid", np.arange(-2.0, 2.01, 0.5)), dtype=torch.float64)

    def sigma_u(self):
        if self.o.get("u") == 1:
            return torch.exp(self.log_sigma_u)
        return torch.tensor(float(self.o.get("fix_su", 0.0)), dtype=torch.float64)

    def opp_game(self, H, O, u=0.0):
        """每盤對手證據 opp_g(r)，(盤, r)；u 平移配對核中心（對手比配對規則預期的強 u 級）。"""
        lv = torch.arange(K, dtype=torch.float64)
        tau_o = torch.exp(self.log_tau_o)
        delta = torch.where(lv < KYU_LEVELS, self.delta_kyu, self.delta_dan)
        d = lv[None, :] - lv[:, None]
        cen = H[:, None, None] * delta[None, :, None] + u
        logk = -0.5 * ((d[None] - cen) / torch.exp(self.log_sigma_m)) ** 2
        logk = logk - torch.logsumexp(logk, -1, keepdim=True)
        lo = torch.log_softmax(tau_o * O, -1) + float(np.log(K))
        opp = torch.logsumexp(logk + lo[:, None, :], -1)
        e = torch.sigmoid(self.logit_eps_o)
        return torch.logaddexp(torch.log1p(-e) + opp, torch.log(e).expand_as(opp))

    def own_q(self, A, T):
        lv = torch.arange(K, dtype=torch.float64)
        own = torch.exp(self.log_tau_t) * torch.sparse.mm(A, T)
        b = torch.tensor(SHIFTS, dtype=torch.float64)
        lp = -0.5 * (b / torch.exp(self.log_sigma_b)) ** 2
        lp = lp - torch.logsumexp(lp, 0)
        idx = (lv[:, None] + b[None, :]).clamp(0, K - 1).long()
        return torch.logsumexp(own[:, idx] + lp[None, None, :], -1)

    def forward(self, D):
        A, H, T, O = D["A"], D["H"], D["T"], D["O"]
        su = self.sigma_u()
        if self.o.get("u") and float(su) > 1e-6:
            U = self.ugrid
            lp = -0.5 * (U / su) ** 2
            lp = lp - torch.logsumexp(lp, 0)
            st = torch.stack([torch.sparse.mm(A, self.opp_game(H, O, float(u))) for u in U], -1)   # (題, r, U)
            opp = torch.logsumexp(st + lp[None, None, :], -1)
        else:
            opp = torch.sparse.mm(A, self.opp_game(H, O))
        return torch.log_softmax(self.own_q(A, T) + opp + self.bias, -1)


def half_resid(m, sp, D, rng_seed=0, by_class_mean=None):
    """G0：每位玩家把自己的棋局隨機分兩半，只用對手證據（或只用自己的證據）估等級，回傳兩半的殘差。"""
    with torch.no_grad():
        po = m.opp_game(D["H"], D["O"]).numpy()                       # (盤, r)
        pt = (torch.exp(m.log_tau_t) * D["T"]).numpy()
    z = sp["z"]
    players, y = np.asarray(z["player"]), np.asarray(z["y"]).astype(int)
    hd = np.asarray(sp["hd"])
    rng = np.random.default_rng(rng_seed)
    lv = np.arange(K)
    out = {"opp": [], "own": []}
    meta = []
    for p in np.unique(players):
        g = np.nonzero(players == p)[0]
        if len(g) < 8:
            continue
        g = rng.permutation(g)
        h1, h2 = g[: len(g) // 2], g[len(g) // 2: 2 * (len(g) // 2)]
        for key, L in (("opp", po), ("own", pt)):
            r = []
            for h in (h1, h2):
                s = L[h].sum(0)
                pp = np.exp(s - s.max()); pp /= pp.sum()
                r.append((pp * lv).sum())
            out[key].append(r)
        meta.append((p, y[g[0]], len(g), (hd[g] != 0).mean()))
    return {k: np.asarray(v) for k, v in out.items()}, np.asarray(meta, dtype=object)


def g0(L, m):
    """殘差 = 估計 − 真實；先扣掉每個真實等級的平均殘差（在保留玩家上估），再看兩半的相關（以玩家為單位 bootstrap）。"""
    rf, mf = half_resid(m, L.d["fit"], L.Df)
    rv, mv = half_resid(m, L.d["val"], L.Dv)
    yf, yv = mf[:, 1].astype(int), mv[:, 1].astype(int)
    res = {}
    for key in ("opp", "own"):
        ef = rf[key] - yf[:, None]
        cm = np.array([ef[yf == c].mean() if (yf == c).any() else 0.0 for c in range(K)])
        for nm, e, yy in (("保留", ef, yf), ("驗證", rv[key] - yv[:, None], yv)):
            e = e - cm[yy][:, None]
            a, b = e[:, 0], e[:, 1]
            rho = np.corrcoef(a, b)[0, 1]
            cov = np.mean((a - a.mean()) * (b - b.mean()))
            rng = np.random.default_rng(1)
            bs = []
            for _ in range(2000):
                i = rng.integers(0, len(a), len(a))
                bs.append(np.corrcoef(a[i], b[i])[0, 1])
            lo, hi = np.percentile(bs, [2.5, 97.5])
            # 共用成分的尺度：cov ≈ Var(共用)；每半獨立 ≈ Var(e) − cov
            sh = np.sqrt(max(cov, 0)); ind = np.sqrt(max(np.var(np.concatenate([a, b])) - cov, 0))
            res[(key, nm)] = (rho, lo, hi, sh, ind, len(a))
            print(f"G0 {'對手' if key == 'opp' else '自己'} {nm}：兩半殘差相關 {rho:+.3f} [{lo:+.3f}, {hi:+.3f}]  "
                  f"共用≈{sh:.2f} 級、每半獨立≈{ind:.2f} 級（{len(a)} 位玩家）", flush=True)
    # 依真實等級分開看（對手、驗證＋保留合併）
    e_all = np.concatenate([rf["opp"] - yf[:, None], rv["opp"] - yv[:, None]])
    y_all = np.concatenate([yf, yv])
    ef = rf["opp"] - yf[:, None]
    cm = np.array([ef[yf == c].mean() if (yf == c).any() else 0.0 for c in range(K)])
    e_all = e_all - cm[y_all][:, None]
    for grp, sel in (("級位 (D–A)", y_all < KYU_LEVELS), ("段位 (1D–6D)", y_all >= KYU_LEVELS)):
        a, b = e_all[sel, 0], e_all[sel, 1]
        print(f"   對手 {grp}：相關 {np.corrcoef(a, b)[0, 1]:+.3f}（{sel.sum()} 位）", flush=True)
    return res


if __name__ == "__main__":
    import pickle
    lab.Gen = MMU
    t0 = time.time()
    L = lab3.LabM(NAMES)
    print(f"載入四主幹：保留 {len(L.qf)} 題 / {len(np.unique(L.pqf))} 位、驗證 {len(L.qv)} 題 / {len(np.unique(L.pqv))} 位、"
          f"盤數 {len(L.d['fit']['T'])} / {len(L.d['val']['T'])}  [{time.time() - t0:.0f}s]", flush=True)
    which = sys.argv[1:] or ["base", "g0", "g3"]
    R = {}
    L.base = L.run({}, "A0：四主幹 + robust（σ_u=0）")
    base_m = L.base["m"]
    print("    參數", {k: round(float(v.detach()), 3) for k, v in base_m.named_parameters() if k != "bias"}, flush=True)
    R["A0"] = {k: L.base[k] for k in ("scv", "sv", "Lcv", "Lv", "cv", "val")}
    if "g0" in which:
        R["G0"] = g0(L, base_m)
    if "g2" in which:
        for su in (0.5, 1.0):
            r = L.run({"u": 2, "fix_su": su}, f"G2：固定 σ_u={su}")
            R[f"G2_{su}"] = {k: r[k] for k in ("scv", "sv", "cv", "val", "gcv", "secv", "gv", "sev")}
    if "g3" in which:
        r = L.run({"u": 1, "su0": 0.5}, "G3：σ_u 一起學（9 點 ±2）")
        pr = {k: round(float(v.detach()), 3) for k, v in r["m"].named_parameters() if k != "bias"}
        print("    參數", pr, "σ_u =", round(float(r["m"].sigma_u()), 3), flush=True)
        R["G3"] = {k: r[k] for k in ("scv", "sv", "Lcv", "Lv", "cv", "val", "gcv", "secv", "gv", "sev")}
        R["G3"]["params"] = pr
        if "g3b" in which:
            r = L.run({"u": 1, "su0": 0.5, "ugrid": np.arange(-3, 3.01, 0.6)}, "G3b：σ_u 一起學（11 點，±3）")
    pickle.dump(R, open("lab5.pkl", "wb"))
    print(f"完成 [{time.time() - t0:.0f}s]", flush=True)
