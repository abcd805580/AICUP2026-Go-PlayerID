import numpy as np, torch
import lab
from lab import K, KYU_LEVELS, SHIFTS


class Rob(torch.nn.Module):
    """robust：每盤證據和「沒資訊」混合（ε 學出來）；lap：自己的偏移 b 用 Laplace 先驗。"""
    def __init__(self, opts, ch=None, cn=None):
        super().__init__()
        self.o = opts
        p = lambda v: torch.nn.Parameter(torch.tensor(v, dtype=torch.float64))  # noqa: E731
        self.log_sigma_b, self.log_sigma_m = p(0.0), p(-0.5)
        self.delta = p([0.3, 0.7]); self.bias = p([0.0] * K)
        self.log_tau_t, self.log_tau_o = p(-0.9), p(-1.4)
        self.lo_t, self.lo_o = p(-3.0), p(-3.0)          # logit ε

    def forward(self, D):
        lv = torch.arange(K, dtype=torch.float64)
        A, H, T, O = D["A"], D["H"], D["T"], D["O"]
        tau_t, tau_o = torch.exp(self.log_tau_t), torch.exp(self.log_tau_o)
        d = lv[None, :] - lv[:, None]
        delta = torch.where(lv < KYU_LEVELS, self.delta[0], self.delta[1])
        cen = H[:, None, None] * delta[None, :, None]
        logk = -0.5 * ((d[None] - cen) / torch.exp(self.log_sigma_m)) ** 2
        logk = logk - torch.logsumexp(logk, -1, keepdim=True)
        lo = torch.log_softmax(tau_o * O, -1) + np.log(K)                        # (盤, o)，對 o 平均 = 1
        opp = torch.logsumexp(logk + lo[:, None, :], -1)                         # (盤, r)
        if self.o.get("rob_o"):
            e = torch.sigmoid(self.lo_o)
            opp = torch.logaddexp(torch.log1p(-e) + opp, torch.log(e).expand_as(opp))
        lt = torch.log_softmax(tau_t * T, -1) + np.log(K)
        if self.o.get("rob_t"):
            e = torch.sigmoid(self.lo_t)
            lt = torch.logaddexp(torch.log1p(-e) + lt, torch.log(e).expand_as(lt))
        own = torch.sparse.mm(A, lt)
        b = torch.tensor(SHIFTS, dtype=torch.float64)
        sb = torch.exp(self.log_sigma_b)
        lp = -(b.abs() / sb) if self.o.get("lap") else -0.5 * (b / sb) ** 2
        lp = lp - torch.logsumexp(lp, 0)
        idx = (lv[:, None] + b[None, :]).clamp(0, K - 1).long()
        own = torch.logsumexp(own[:, idx] + lp[None, None, :], -1)
        return torch.log_softmax(own + torch.sparse.mm(A, opp) + self.bias, -1)


lab.Gen = Rob
L = lab.Lab()
L.base = L.run({}, "Rob 架構、ε 不用（應同現在交的）")
for o, n in (({"rob_o": 1}, "對手每盤可能沒資訊"), ({"rob_t": 1}, "自己每盤可能沒資訊"),
             ({"rob_o": 1, "rob_t": 1}, "兩邊都可能沒資訊"), ({"lap": 1}, "自己偏移用 Laplace 先驗")):
    r = L.run(o, n)
    print("   ", {k: np.round(v.detach().numpy(), 3).tolist() for k, v in r["m"].named_parameters() if k != "bias"}, flush=True)
