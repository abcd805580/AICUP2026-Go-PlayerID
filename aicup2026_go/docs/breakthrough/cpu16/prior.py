import json, numpy as np, sys
sys.path.insert(0, ".")
from lab import load, questions
from src.meta_matchmaking import load_evidence, prev_evidence, model_from_params, mm_apply
from src.meta_shift import SCALARS
from src.rank_metric import bayes_decision
S = "scratch"
rec = json.load(open(f"{S}/brk/mm_out/mm_choice.json"))
ev = load_evidence(prev_evidence(rec)); m = model_from_params(rec["params"]); w = np.asarray(rec["shift"]["w"])
d = load(); (qf, labf, pqf), (qv, labv, pqv) = questions(d)
Lv = mm_apply(m, ev, "val", qv, list(range(len(SCALARS))), w)
def post(L):
    P = np.exp(L - L.max(1, keepdims=True)); return P / P.sum(1, keepdims=True)
Pv = post(Lv); nv = np.array([len(q) for q in qv])
sc = lambda dec, lab: np.where(dec == lab, 1, np.where(abs(dec - lab) == 1, np.exp(-1), 0))
def em(P, it=200):
    pi = np.full(10, .1)
    for _ in range(it):
        Q = P * pi; Q /= Q.sum(1, keepdims=True); pi = Q.mean(0)
    return pi
Ppub, Ppriv = np.load("P_pub.npy"), np.load("P_priv.npy")
pi_pub, pi_priv = em(Ppub), em(Ppriv)
print("EM 估的先驗 public ：" + " ".join(f"{x:.3f}" for x in pi_pub))
print("EM 估的先驗 private：" + " ".join(f"{x:.3f}" for x in pi_priv))
print("EM 估的先驗 驗證   ：" + " ".join(f"{x:.3f}" for x in em(Pv)))
rng = np.random.default_rng(0)
idx = {(k, nb): np.nonzero((labv == k) & (nv == nb))[0] for k in range(10) for nb in (5, 10, 15, 20)}
def draw(pi):
    out = []
    for nb in (5, 10, 15, 20):
        cnt = rng.multinomial(100, pi)
        for k in range(10):
            if cnt[k]: out.append(rng.choice(idx[(k, nb)], cnt[k]))
    return np.concatenate(out)
def tilt_to(P, target):        # 後驗乘 exp(t·k)，讓期望等級平均降到 target
    lo, hi = -2.0, 2.0
    for _ in range(60):
        t = (lo + hi) / 2; Q = P * np.exp(t * np.arange(10)); Q /= Q.sum(1, keepdims=True)
        if (Q @ np.arange(10)).mean() > target: hi = t
        else: lo = t
    return Q
for name, pi_true, shift in (("均衡、沒有偏移", np.full(10, .1), 0.0), ("均衡、但測試看起來弱 0.44 級", np.full(10, .1), -0.44),
                             ("先驗像 public 的 EM 估計", pi_pub, 0.0), ("先驗像 private 的 EM 估計", pi_priv, 0.0)):
    base, adapt = [], []
    for _ in range(400):
        ii = draw(pi_true); P = Pv[ii]; lab = labv[ii]
        if shift: P = tilt_to(P, (P @ np.arange(10)).mean() + shift)
        base.append(sc(bayes_decision(P), lab).mean())
        pi = em(P); Q = P * pi; Q /= Q.sum(1, keepdims=True)
        adapt.append(sc(bayes_decision(Q), lab).mean())
    base, adapt = np.array(base), np.array(adapt)
    print(f"{name:26s} 現在 {base.mean():.4f} ± {base.std():.4f} | EM 調先驗 {adapt.mean():.4f}（差 {np.mean(adapt-base):+.4f} ± {np.std(adapt-base):.4f}）")
