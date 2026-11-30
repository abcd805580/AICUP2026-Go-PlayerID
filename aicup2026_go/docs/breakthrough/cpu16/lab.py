"""CPU 方向探索（11/16）：階層模型的變體，同一套評估（保留玩家 5 折 + 驗證玩家配對）。"""
import json
import sys
import time

import numpy as np
import torch

sys.path.insert(0, ".")
from src.meta_matchmaking import K, KYU_LEVELS, SHIFTS, per_game, player_folds  # noqa: E402
from src.meta_shift import SCALARS, question_scalars, shift_bases  # noqa: E402
from src.meta_strength import apply, fit_theta  # noqa: E402
from src.meta_tied import channels, per_player_se, score  # noqa: E402
from src.rank_metric import make_questions  # noqa: E402

S = "scratch"
EV = {
    "k02": (f"{S}/k02/feats_holdout__k02_kata_b18_ft_ho80.npz", f"{S}/k02/mk/meta_tied_choice.json",
            f"{S}/k02/feats_val__k02_kata_b18_ft_ho80.npz"),
}
torch.set_num_threads(8)


def load(name="k02"):
    f, c, v = EV[name]
    ch = json.load(open(c))
    out = {}
    for split, path in (("fit", f), ("val", v)):
        z = np.load(path)
        T, O, hd = per_game(z, ch)
        F, cn = channels(z)
        F = F / np.asarray(ch["std"])
        names = [str(n) for n in z["names"]]
        X = np.asarray(z["X"], np.float64)
        out[split] = dict(z=z, T=T, O=O, hd=hd, F=F, cn=cn, X=X, names=names,
                          logn_t=X[:, names.index("t_log_n")], logn_o=X[:, names.index("o_log_n")])
    out["choice"] = ch
    return out


def questions(d):
    zf, zv = d["fit"]["z"], d["val"]["z"]
    qf, labf, pqf = make_questions(zf["player"], zf["y"].astype(int), 40, "test", seed=1)
    qv, labv, pqv = make_questions(zv["player"], zv["y"].astype(int), 80, "test", seed=int(zv["seed"]) + 1009)
    return (qf, labf, pqf), (qv, labv, pqv)


def sparseA(qs, G):
    rows = np.concatenate([np.full(len(q), i) for i, q in enumerate(qs)])
    cols = np.concatenate([np.asarray(q) for q in qs])
    return torch.sparse_coo_tensor(np.vstack([rows, cols]), np.ones(len(rows)), (len(qs), G), dtype=torch.float64).coalesce()


def t64(a):
    return torch.tensor(np.asarray(a), dtype=torch.float64)


class Gen(torch.nn.Module):
    """opts: split_sig（σ_m、σ_b 分級位／段位）、lenw（每盤證據乘 exp(γ·(log手數 − 平均))）、
    disc（離散配對核：每種情況對 o−r ∈ −3..3 各一個 logit）、chan（目標／對手各通道權重一起學）、
    sig_lv（σ_b、σ_m 每個等級各一個）、tau_lv（τ_o 分級位／段位）。"""

    def __init__(self, opts, ch=None, cn=None):
        super().__init__()
        self.o = opts
        p = lambda v: torch.nn.Parameter(torch.tensor(v, dtype=torch.float64))  # noqa: E731
        ns = K if opts.get("sig_lv") else (2 if opts.get("split_sig") else 1)
        self.log_sigma_b = p([0.0] * ns)
        self.log_sigma_m = p([0.0] * ns)
        self.delta = p([0.3, 0.7])
        self.bias = p([0.0] * K)
        self.log_tau_t = p(0.0)
        self.log_tau_o = p([0.0, 0.0] if opts.get("tau_lv") else [0.0])
        if opts.get("lenw"):
            self.gam = p([0.0, 0.0])
        if opts.get("disc"):
            dd = np.arange(-3, 4)
            init = []
            for c in range(4):                       # 互先-級位、互先-段位、讓先(目標弱)-級位、讓先(目標弱)-段位
                cen = (0.3 if c % 2 == 0 else 0.7) * (c >= 2)
                init.append(-0.5 * ((dd - cen) / 0.6) ** 2)
            self.kl = p(np.array(init).tolist())
        if opts.get("chan"):
            w = ch["best"]["weights"]
            self.wt = p([w.get(c, 0.0) for c in cn if c.startswith("t_")])
            self.wo = p([w.get(c, 0.0) for c in cn if c.startswith("o_")])

    def lvvec(self, v):
        if v.numel() == K:
            return v
        lv = torch.arange(K)
        return v[0] if v.numel() == 1 else torch.where(lv < KYU_LEVELS, v[0], v[1])

    def forward(self, D):
        lv = torch.arange(K, dtype=torch.float64)
        A, H = D["A"], D["H"]
        if self.o.get("chan"):
            T = torch.einsum("gkc,c->gk", D["Ft"], self.wt)
            O = torch.einsum("gkc,c->gk", D["Fo"], self.wo)
        else:
            T, O = D["T"], D["O"]
        if self.o.get("lenw"):
            T = T * torch.exp(self.gam[0] * D["ln_t"])[:, None]
            O = O * torch.exp(self.gam[1] * D["ln_o"])[:, None]
        tau_t = torch.exp(self.log_tau_t)
        tau_o = self.lvvec(torch.exp(self.log_tau_o))          # 依目標等級 r
        d = lv[None, :] - lv[:, None]                             # [r, o] = o − r
        if self.o.get("disc"):
            kyu = (lv < KYU_LEVELS).long()                       # (r,)
            dan = 1 - kyu
            # 每盤每個 r：類別 = 2*讓先 + 段位；讓先且目標執白 → 鏡像（o−r 取負）
            hd1 = (H != 0).long()
            sgn = torch.where(H < 0, -1.0, 1.0)
            cls = 2 * hd1[:, None] + dan[None, :]                 # (盤, r)
            off = (sgn[:, None, None] * d[None]).round().long().clamp(-3, 3) + 3      # (盤, r, o)
            far = (d.abs() > 3)[None].expand(len(H), K, K)
            kl = self.kl[cls[:, :, None].expand(-1, -1, K), off]
            logk = torch.where(far, torch.tensor(-30.0, dtype=torch.float64), kl)
        else:
            sm = self.lvvec(torch.exp(self.log_sigma_m))
            sm = sm if sm.dim() else sm.expand(K)
            delta = torch.where(lv < KYU_LEVELS, self.delta[0], self.delta[1])
            cen = H[:, None, None] * delta[None, :, None]
            logk = -0.5 * ((d[None] - cen) / sm[None, :, None]) ** 2
        logk = logk - torch.logsumexp(logk, -1, keepdim=True)
        if tau_o.dim():
            opp = torch.logsumexp(logk + tau_o[None, :, None] * O[:, None, :], -1)
        else:
            opp = torch.logsumexp(logk + tau_o * O[:, None, :], -1)
        own = tau_t * torch.sparse.mm(A, T)
        b = torch.tensor(SHIFTS, dtype=torch.float64)
        sb = self.lvvec(torch.exp(self.log_sigma_b))
        sb = sb if sb.dim() else sb.expand(K)
        lp = -0.5 * (b[None, :] / sb[:, None]) ** 2                # (r, b)
        lp = lp - torch.logsumexp(lp, 1, keepdim=True)
        idx = (lv[:, None] + b[None, :]).clamp(0, K - 1).long()
        own = torch.logsumexp(own[:, idx] + lp[None], -1)
        return torch.log_softmax(own + torch.sparse.mm(A, opp) + self.bias, -1)


def make_D(sp, qs, extra=None):
    D = dict(T=t64(sp["T"]), O=t64(sp["O"]), H=t64(sp["hd"]), A=sparseA(qs, len(sp["T"])))
    ln_t, ln_o = sp["logn_t"], sp["logn_o"]
    D["ln_t"], D["ln_o"] = t64(ln_t - 4.5), t64(ln_o - 4.5)
    cn = sp["cn"]
    D["Ft"] = t64(sp["F"][:, :, [i for i, c in enumerate(cn) if c.startswith("t_")]])
    D["Fo"] = t64(sp["F"][:, :, [i for i, c in enumerate(cn) if c.startswith("o_")]])
    if extra:
        D.update(extra)
    return D


def subD(D, rows):
    E = dict(D)
    E["A"] = torch.index_select(D["A"], 0, torch.tensor(np.asarray(rows))).coalesce()
    return E


def fit(D, lab, opts, ch=None, cn=None, iters=300, l2w=1e-3):
    torch.manual_seed(0)
    m = Gen(opts, ch, cn)
    opt = torch.optim.LBFGS(m.parameters(), max_iter=iters, tolerance_grad=1e-9, tolerance_change=1e-12,
                            line_search_fn="strong_wolfe")
    y = torch.tensor(np.asarray(lab))
    w0 = None
    if opts.get("chan"):
        w0 = (m.wt.detach().clone(), m.wo.detach().clone())

    def closure():
        opt.zero_grad()
        loss = torch.nn.functional.nll_loss(m(D), y) + 1e-3 * (m.bias ** 2).sum()
        if w0 is not None:
            loss = loss + opts.get("chan_l2", 1e-3) * (((m.wt - w0[0]) ** 2).sum() + ((m.wo - w0[1]) ** 2).sum())
        if opts.get("disc"):
            loss = loss + opts.get("disc_l2", 1e-3) * (m.kl ** 2).sum()
        loss.backward()
        return loss

    opt.step(closure)
    return m


def L_of(m, D):
    with torch.no_grad():
        return m(D).numpy()


class Lab:
    def __init__(self, name="k02"):
        self.d = load(name)
        (self.qf, self.labf, self.pqf), (self.qv, self.labv, self.pqv) = questions(self.d)
        self.Df = make_D(self.d["fit"], self.qf)
        self.Dv = make_D(self.d["val"], self.qv)
        self.fold = player_folds(self.pqf, 5)
        self.nf = np.array([len(q) for q in self.qf], float)
        self.nv = np.array([len(q) for q in self.qv], float)
        use = list(range(len(SCALARS)))
        self.Bf = shift_bases(question_scalars([self.d["fit"]["z"]], self.qf), use)
        self.Bv = shift_bases(question_scalars([self.d["val"]["z"]], self.qv), use)
        self.base = None

    def run(self, opts, name, verbose=True):
        t0 = time.time()
        ch, cn = self.d["choice"], self.d["fit"]["cn"]
        Lcv = np.zeros((len(self.qf), K))
        for k in range(5):
            tr, te = np.nonzero(self.fold != k)[0], np.nonzero(self.fold == k)[0]
            m = fit(subD(self.Df, tr), self.labf[tr], opts, ch, cn)
            Lcv[te] = L_of(m, subD(self.Df, te))
        m = fit(self.Df, self.labf, opts, ch, cn)
        Lh = L_of(m, self.Df)
        th = fit_theta(Lh, self.Bf, self.nf, self.labf, 0.0, 0.01)
        Lv = apply(L_of(m, self.Dv), self.Bv, self.nv, 0.0, th)
        scv, sv = score(Lcv, self.labf), score(Lv, self.labv)
        nll_cv = -Lcv[np.arange(len(self.labf)), self.labf].mean()
        nll_v = -(Lv - np.log(np.exp(Lv).sum(1, keepdims=True)))[np.arange(len(self.labv)), self.labv].mean()
        r = dict(name=name, cv=scv.mean(), val=sv.mean(), nll_cv=nll_cv, nll_v=nll_v, scv=scv, sv=sv, m=m, Lcv=Lcv, Lv=Lv)
        if self.base is not None:
            b = self.base
            r["gcv"], r["secv"] = scv.mean() - b["scv"].mean(), per_player_se(scv - b["scv"], self.pqf)
            r["gv"], r["sev"] = sv.mean() - b["sv"].mean(), per_player_se(sv - b["sv"], self.pqv)
        if verbose:
            g = (f" | 保留 {r['gcv']:+.4f}±{r['secv']:.4f}  驗證 {r['gv']:+.4f}±{r['sev']:.4f}" if "gcv" in r else "")
            print(f"{name:28s} 保留 {r['cv']:.4f} (nll {nll_cv:.4f})  驗證 {r['val']:.4f} (nll {nll_v:.4f}){g}  [{time.time() - t0:.0f}s]",
                  flush=True)
        return r
