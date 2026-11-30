import sys, numpy as np, torch
import lab
from lab import K, KYU_LEVELS, SHIFTS, S, per_game, channels, make_D, questions, player_folds, shift_bases, question_scalars, SCALARS
EVS = {"k02": "k02/feats_{}__k02_kata_b18_ft_ho80.npz|k02/mk", "k03": "k03/feats_{}__k03_kata_b18_ft2_ho80.npz|k03/mk",
       "k04": "k04/feats_{}__k04_kata_b18_ft_s2_ho80.npz|k04/mk", "k06": "k06/feats_{}__k06_kata_b18_both_ho80.npz|k06/mk"}
import json

def load_multi(names):
    out = {}
    chs = []
    for nm in names:
        f, c = EVS[nm].split("|"); chs.append((nm, f, json.load(open(f"{S}/{c}/meta_tied_choice.json"))))
    for split, tag in (("fit", "holdout"), ("val", "val")):
        zs = [np.load(f"{S}/" + f.format(tag)) for _, f, _ in chs]
        parts = [per_game(z, ch) for z, (_, _, ch) in zip(zs, chs)]
        T = np.mean([p[0] for p in parts], 0); O = np.mean([p[1] for p in parts], 0)
        z = zs[0]; names_ = [str(n) for n in z["names"]]; X = np.asarray(z["X"], np.float64)
        F, cn = channels(z)
        out[split] = dict(z=z, zs=zs, T=T, O=O, hd=parts[0][2], F=F, cn=cn, X=X, names=names_,
                          logn_t=X[:, names_.index("t_log_n")], logn_o=X[:, names_.index("o_log_n")])
    out["choice"] = chs[0][2]
    return out


class Rob2(torch.nn.Module):
    """opts: rob（0 不用、1 混「沒資訊」、2 混寬高斯）；eps_hd（讓先／互先各一個 ε）"""
    def __init__(self, opts, ch=None, cn=None):
        super().__init__()
        self.o = opts
        p = lambda v: torch.nn.Parameter(torch.tensor(v, dtype=torch.float64))  # noqa: E731
        self.log_sigma_b, self.log_sigma_m = p(0.0), p(-0.5)
        self.delta = p([0.3, 0.7]); self.bias = p([0.0] * K)
        self.log_tau_t, self.log_tau_o = p(-0.9), p(-1.4)
        self.lo = p([-1.0, -1.0]); self.log_sw = p(0.7)

    def forward(self, D):
        lv = torch.arange(K, dtype=torch.float64)
        A, H, T, O = D["A"], D["H"], D["T"], D["O"]
        tau_t, tau_o = torch.exp(self.log_tau_t), torch.exp(self.log_tau_o)
        d = lv[None, :] - lv[:, None]
        delta = torch.where(lv < KYU_LEVELS, self.delta[0], self.delta[1])
        cen = H[:, None, None] * delta[None, :, None]
        logk = -0.5 * ((d[None] - cen) / torch.exp(self.log_sigma_m)) ** 2
        logk = logk - torch.logsumexp(logk, -1, keepdim=True)
        rob = self.o.get("rob", 0)
        e = torch.sigmoid(self.lo)
        eg = torch.where(H != 0, e[1], e[0]) if self.o.get("eps_hd") else e[0].expand(len(H))
        if rob == 2:
            lw = -0.5 * (d / torch.exp(self.log_sw)) ** 2
            lw = (lw - torch.logsumexp(lw, -1, keepdim=True))[None].expand_as(logk)
            logk = torch.logaddexp(torch.log1p(-eg)[:, None, None] + logk, torch.log(eg)[:, None, None] + lw)
        lo = torch.log_softmax(tau_o * O, -1) + np.log(K)
        opp = torch.logsumexp(logk + lo[:, None, :], -1)
        if rob == 1:
            opp = torch.logaddexp(torch.log1p(-eg)[:, None] + opp, torch.log(eg)[:, None].expand_as(opp))
        lt = torch.log_softmax(tau_t * T, -1) + np.log(K)
        own = torch.sparse.mm(A, lt)
        b = torch.tensor(SHIFTS, dtype=torch.float64)
        lp = -0.5 * (b / torch.exp(self.log_sigma_b)) ** 2
        lp = lp - torch.logsumexp(lp, 0)
        idx = (lv[:, None] + b[None, :]).clamp(0, K - 1).long()
        own = torch.logsumexp(own[:, idx] + lp[None, None, :], -1)
        return torch.log_softmax(own + torch.sparse.mm(A, opp) + self.bias, -1)


class LabM(lab.Lab):
    def __init__(self, names):
        self.d = load_multi(names)
        (self.qf, self.labf, self.pqf), (self.qv, self.labv, self.pqv) = questions(self.d)
        self.Df = make_D(self.d["fit"], self.qf); self.Dv = make_D(self.d["val"], self.qv)
        self.fold = player_folds(self.pqf, 5)
        self.nf = np.array([len(q) for q in self.qf], float); self.nv = np.array([len(q) for q in self.qv], float)
        use = list(range(len(SCALARS)))
        self.Bf = shift_bases(question_scalars(self.d["fit"]["zs"], self.qf), use)
        self.Bv = shift_bases(question_scalars(self.d["val"]["zs"], self.qv), use)
        self.base = None

lab.Gen = Rob2
if __name__ == "__main__":
    import pickle
    L1 = LabM(["k02"])
    L1.base = L1.run({}, "現在交的（k02）")
    base = L1.base
    rows = [(["k02"], {"rob": 1}, "k02 + 對手混沒資訊"), (["k02"], {"rob": 1, "eps_hd": 1}, "k02 + 對手混沒資訊（ε 分讓先）"),
            (["k02"], {"rob": 2}, "k02 + 對手混寬高斯"), (["k02"], {"rob": 2, "eps_hd": 1}, "k02 + 對手混寬高斯（ε 分讓先）"),
            (["k02", "k03", "k04"], {}, "k02+k03+k04"), (["k02", "k03", "k04"], {"rob": 1}, "k02+k03+k04 + 對手混沒資訊"),
            (["k02", "k03", "k04"], {"rob": 2}, "k02+k03+k04 + 對手混寬高斯"),
            (["k02", "k03", "k04", "k06"], {"rob": 2}, "四個主幹 + 對手混寬高斯")]
    cache = {("k02",): L1}
    R = {}
    for names, o, nm in rows:
        key = tuple(names)
        if key not in cache:
            cache[key] = LabM(names)
        Lx = cache[key]; Lx.base = base
        r = Lx.run(o, nm)
        print("    ", {k: np.round(v.detach().numpy(), 3).tolist() for k, v in r["m"].named_parameters() if k != "bias"}, flush=True)
        R[nm] = {k: r[k] for k in ("scv", "sv", "Lcv", "Lv", "cv", "val")}
    pickle.dump(R, open("lab3.pkl", "wb"))
