import pickle
from lab import Lab
L = Lab()
L.base = L.run({}, "現在交的")
V = [({"split_sig": 1}, "σ_m σ_b 分級位/段位"),
     ({"sig_lv": 1}, "σ_m σ_b 每級各一"),
     ({"tau_lv": 1}, "τ_o 分級位/段位"),
     ({"lenw": 1}, "每盤依手數加權"),
     ({"disc": 1}, "離散配對核"),
     ({"disc": 1, "disc_l2": 1e-2}, "離散配對核 L2 1e-2"),
     ({"chan": 1}, "通道權重一起學"),
     ({"chan": 1, "chan_l2": 1e-2}, "通道權重一起學 L2 1e-2"),
     ({"split_sig": 1, "lenw": 1, "tau_lv": 1}, "分級段+手數+τ分"),
    ]
R = {}
for o, n in V:
    r = L.run(o, n)
    R[n] = {k: r[k] for k in ("cv", "val", "gcv", "secv", "gv", "sev", "nll_cv", "nll_v")}
    R[n]["params"] = {k: v.detach().numpy().tolist() for k, v in r["m"].named_parameters()}
pickle.dump(R, open("run1.pkl", "wb"))
