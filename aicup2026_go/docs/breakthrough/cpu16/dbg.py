import numpy as np, torch
from lab import Lab, fit, L_of, subD
L = Lab()
ch, cn = L.d["choice"], L.d["fit"]["cn"]
for o in ({}, {"lenw": 1}, {"split_sig": 1}):
    m = fit(L.Df, L.labf, o, ch, cn)
    Lh = L_of(m, L.Df)
    print(o, "train nll", -Lh[np.arange(len(L.labf)), L.labf].mean(), {k: np.round(v.detach().numpy(), 3).tolist() for k, v in m.named_parameters() if k != "bias"})
    for k in range(5):
        tr, te = np.nonzero(L.fold != k)[0], np.nonzero(L.fold == k)[0]
        mm = fit(subD(L.Df, tr), L.labf[tr], o, ch, cn)
        Lt = L_of(mm, subD(L.Df, te)); Ltr = L_of(mm, subD(L.Df, tr))
        print("  fold", k, "tr", round(-Ltr[np.arange(len(tr)), L.labf[tr]].mean(), 4), "te", round(-Lt[np.arange(len(te)), L.labf[te]].mean(), 4),
              {kk: np.round(v.detach().numpy(), 3).tolist() for kk, v in mm.named_parameters() if kk in ("gam", "log_sigma_b", "log_sigma_m", "log_tau_o")})
