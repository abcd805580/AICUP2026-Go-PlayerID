"""G2（其他參數凍結在 A0、只加 σ_u）與 G4（自己和對手共用同一個玩家偏移：對手配對核中心挪 λ·b）。
lab5b：自己（一半）×對手（另一半）殘差相關 +0.47～+0.51 → 對手的共用偏差和自己的共用偏差大多是同一件事，
A 把兩者當獨立的證據，同一份「這個人比標籤強／弱」算了兩次。λ = 0 時和 A 完全相同。"""
import sys
import time

import numpy as np
import torch

import lab
import lab3
import lab5
from lab import K, SHIFTS
from src.meta_strength import apply, fit_theta
from src.meta_tied import per_player_se, score


class MMJ(lab5.MMU):
    def __init__(self, opts, ch=None, cn=None):
        super().__init__(opts, ch, cn)
        if opts.get("lam"):
            self.lam = torch.nn.Parameter(torch.tensor(float(opts.get("lam0", 0.5)), dtype=torch.float64))

    def forward(self, D):
        if not self.o.get("lam"):
            return super().forward(D)
        A, H, T, O = D["A"], D["H"], D["T"], D["O"]
        lv = torch.arange(K, dtype=torch.float64)
        own = torch.exp(self.log_tau_t) * torch.sparse.mm(A, T)                     # (題, r)
        b = torch.tensor(SHIFTS, dtype=torch.float64)
        lp = -0.5 * (b / torch.exp(self.log_sigma_b)) ** 2
        lp = lp - torch.logsumexp(lp, 0)
        terms = []
        for j, bb in enumerate(SHIFTS):
            idx = (lv + float(bb)).clamp(0, K - 1).long()
            opp = torch.sparse.mm(A, self.opp_game(H, O, self.lam * float(bb)))     # 對手核中心挪 λ·b
            terms.append(own[:, idx] + opp + lp[j])
        return torch.log_softmax(torch.logsumexp(torch.stack(terms, -1), -1) + self.bias, -1)


def frozen_eval(L, su_list):
    """G2：每折先擬合 A0，再把 σ_u 加上去（其他參數不動）只做前向；驗證玩家用全保留玩家擬合的 A0。"""
    res = {su: np.zeros((len(L.qf), K)) for su in [0.0] + su_list}
    for k in range(5):
        tr, te = np.nonzero(L.fold != k)[0], np.nonzero(L.fold == k)[0]
        m = lab.fit(lab.subD(L.Df, tr), L.labf[tr], {})
        for su in res:
            m.o = {"u": 2 if su else 0, "fix_su": su}
            res[su][te] = lab.L_of(m, lab.subD(L.Df, te))
    m = lab.fit(L.Df, L.labf, {})
    out = {}
    for su in res:
        m.o = {"u": 2 if su else 0, "fix_su": su}
        Lh = lab.L_of(m, L.Df)
        th = fit_theta(Lh, L.Bf, L.nf, L.labf, 0.0, 0.01)
        Lv = apply(lab.L_of(m, L.Dv), L.Bv, L.nv, 0.0, th)
        out[su] = (score(res[su], L.labf), score(Lv, L.labv))
    b0 = out[0.0]
    for su in su_list:
        scv, sv = out[su]
        print(f"G2 σ_u={su:.2f}（其他凍結）  保留 {scv.mean():.4f} {scv.mean() - b0[0].mean():+.4f}±{per_player_se(scv - b0[0], L.pqf):.4f}  "
              f"驗證 {sv.mean():.4f} {sv.mean() - b0[1].mean():+.4f}±{per_player_se(sv - b0[1], L.pqv):.4f}", flush=True)


if __name__ == "__main__":
    lab.Gen = MMJ
    t0 = time.time()
    L = lab3.LabM(lab5.NAMES)
    which = sys.argv[1:] or ["g2", "g4"]
    if "g2" in which:
        frozen_eval(L, [0.25, 0.4, 0.6])
        print(f"  [{time.time() - t0:.0f}s]", flush=True)
    if "g4" in which:
        L.base = L.run({}, "A0")
        r = L.run({"lam": 1, "lam0": 0.5}, "G4：對手核中心挪 λ·b")
        print("    參數", {k: round(float(v.detach()), 3) for k, v in r["m"].named_parameters() if k != "bias"}, flush=True)
    print(f"完成 [{time.time() - t0:.0f}s]", flush=True)
