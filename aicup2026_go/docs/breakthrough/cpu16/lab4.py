import numpy as np, torch, pickle
import lab, lab3
from lab import K, KYU_LEVELS, SHIFTS

GATE = ["o_log_n", "t_log_n", "o_lik_all", "o_ent", "o_top1", "o_likc_std", "dis", "hd"]

def gate_feats(sp):
    X, nm = sp["X"], sp["names"]
    col = lambda c: X[:, nm.index(c)]
    mean10 = lambda b: np.mean([col(f"{b}_{k}") for k in range(10)], 0)
    Tn = sp["T"] - sp["T"].mean(1, keepdims=True); On = sp["O"] - sp["O"].mean(1, keepdims=True)
    et = (np.exp(Tn) / np.exp(Tn).sum(1, keepdims=True)) @ np.arange(10)     # 粗略：自己、對手各自的期望等級
    eo = (np.exp(On) / np.exp(On).sum(1, keepdims=True)) @ np.arange(10)
    f = {"o_log_n": col("o_log_n"), "t_log_n": col("t_log_n"), "o_lik_all": col("o_lik_all"), "o_ent": mean10("o_ent"),
         "o_top1": mean10("o_top1"), "o_likc_std": mean10("o_likc_std"), "dis": np.abs(et - eo), "hd": (sp["hd"] != 0).astype(float)}
    return np.stack([f[g] for g in GATE], 1)


class Gate(torch.nn.Module):
    def __init__(self, opts, ch=None, cn=None):
        super().__init__()
        self.o = opts
        p = lambda v: torch.nn.Parameter(torch.tensor(v, dtype=torch.float64))  # noqa: E731
        self.log_sigma_b, self.log_sigma_m = p(0.3), p(-0.3)
        self.delta = p([0.35, 0.95]); self.bias = p([0.0] * K)
        self.log_tau_t, self.log_tau_o = p(-0.9), p(-0.6)
        self.c = p(0.0); self.wg = p([0.0] * len(GATE))

    def forward(self, D):
        lv = torch.arange(K, dtype=torch.float64)
        A, H, T, O = D["A"], D["H"], D["T"], D["O"]
        tau_t, tau_o = torch.exp(self.log_tau_t), torch.exp(self.log_tau_o)
        d = lv[None, :] - lv[:, None]
        delta = torch.where(lv < KYU_LEVELS, self.delta[0], self.delta[1])
        cen = H[:, None, None] * delta[None, :, None]
        logk = -0.5 * ((d[None] - cen) / torch.exp(self.log_sigma_m)) ** 2
        logk = logk - torch.logsumexp(logk, -1, keepdim=True)
        lo = torch.log_softmax(tau_o * O, -1) + np.log(K)
        opp = torch.logsumexp(logk + lo[:, None, :], -1)
        m = self.wg * torch.tensor(self.o.get("mask", [1.0] * len(GATE)), dtype=torch.float64)
        lg = self.c + D["G"] @ m                                   # 每盤「對手證據沒資訊」的 logit
        opp = torch.logaddexp(torch.nn.functional.logsigmoid(-lg)[:, None] + opp, torch.nn.functional.logsigmoid(lg)[:, None].expand_as(opp))
        lt = torch.log_softmax(tau_t * T, -1) + np.log(K)
        own = torch.sparse.mm(A, lt)
        b = torch.tensor(SHIFTS, dtype=torch.float64)
        lp = -0.5 * (b / torch.exp(self.log_sigma_b)) ** 2
        lp = lp - torch.logsumexp(lp, 0)
        idx = (lv[:, None] + b[None, :]).clamp(0, K - 1).long()
        own = torch.logsumexp(own[:, idx] + lp[None, None, :], -1)
        return torch.log_softmax(own + torch.sparse.mm(A, opp) + self.bias, -1)


def prep(Lx):
    Gf, Gv = gate_feats(Lx.d["fit"]), gate_feats(Lx.d["val"])
    mu, sd = Gf.mean(0), Gf.std(0) + 1e-9
    Lx.Df["G"] = lab.t64((Gf - mu) / sd); Lx.Dv["G"] = lab.t64((Gv - mu) / sd)

lab.Gen = Gate
base = pickle.load(open("base.pkl", "rb"))
for names in (["k02"], ["k02", "k03", "k04"]):
    Lx = lab3.LabM(names); prep(Lx); Lx.base = base
    for mask, nm in (([0] * len(GATE), "固定 ε"), ([1] * len(GATE), "ε 依每盤特徵")):
        r = Lx.run({"mask": mask}, f"{'+'.join(names)} {nm}")
        print("    ", {k: np.round(v.detach().numpy(), 3).tolist() for k, v in r["m"].named_parameters() if k in ("c", "wg", "log_tau_o")}, flush=True)
print("gate features:", GATE)
