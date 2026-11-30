"""G0 補充：自己的共用偏移 b 和對手的共用偏移 u 是不是同一件事？（兩者相關 → 模型目前把同一份資訊算兩次）
用 A0（四主幹 robust）在全部保留玩家上擬合，看「自己那一半」和「對手另一半」的殘差相關（交叉半，避免同一盤棋同時出現在兩邊）。"""
import numpy as np

import lab
import lab3
import lab5

lab.Gen = lab5.MMU
L = lab3.LabM(lab5.NAMES)
m = lab.fit(L.Df, L.labf, {})
for tag, sp, D in (("保留", L.d["fit"], L.Df), ("驗證", L.d["val"], L.Dv)):
    R, meta = lab5.half_resid(m, sp, D)
    y = meta[:, 1].astype(int)
    out = {}
    for k in ("opp", "own"):
        e = R[k] - y[:, None]
        if tag == "保留":
            cm = np.array([e[y == c].mean() for c in range(lab.K)])
            lab5.CM = getattr(lab5, "CM", {})
            lab5.CM[k] = cm
        out[k] = e - lab5.CM[k][y][:, None]
    a = np.concatenate([out["own"][:, 0], out["own"][:, 1]])
    b = np.concatenate([out["opp"][:, 1], out["opp"][:, 0]])
    rng = np.random.default_rng(2)
    n = len(y)
    bs = []
    for _ in range(2000):
        i = rng.integers(0, n, n)
        bs.append(np.corrcoef(np.concatenate([out["own"][i, 0], out["own"][i, 1]]),
                              np.concatenate([out["opp"][i, 1], out["opp"][i, 0]]))[0, 1])
    lo, hi = np.percentile(bs, [2.5, 97.5])
    print(f"{tag}：自己（一半）× 對手（另一半）殘差相關 {np.corrcoef(a, b)[0, 1]:+.3f} [{lo:+.3f}, {hi:+.3f}]（{n} 位）", flush=True)
