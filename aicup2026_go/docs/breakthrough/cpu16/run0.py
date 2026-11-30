import pickle, numpy as np
from lab import Lab
L = Lab()
b = L.run({}, "現在交的（k02 階層模型）")
L.base = b
print(b["m"].log_tau_o, b["m"].delta)
pickle.dump({k: b[k] for k in ("scv", "sv", "Lcv", "Lv")}, open("base.pkl", "wb"))
