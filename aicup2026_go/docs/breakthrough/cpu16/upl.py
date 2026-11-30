import pickle, numpy as np, sys
sys.path.insert(0, ".")
from lab import load, questions
from src.rank_metric import bayes_decision
d = load(); (qf, labf, pqf), (qv, labv, pqv) = questions(d)
b = pickle.load(open("base.pkl", "rb")); r = pickle.load(open("lab3.pkl", "rb"))["四個主幹 + 對手混寬高斯"]
post = lambda L: (lambda P: P / P.sum(1, keepdims=True))(np.exp(L - L.max(1, keepdims=True)))
P0, P1 = post(b["Lv"]), post(r["Lv"])
sc = lambda dec, lab: np.where(dec == lab, 1, np.where(abs(dec - lab) == 1, np.exp(-1), 0))
s0, s1 = sc(bayes_decision(P0), labv), sc(bayes_decision(P1), labv)
nv = np.array([len(q) for q in qv]); rng = np.random.default_rng(0)
idx = {(k, nb): np.nonzero((labv == k) & (nv == nb))[0] for k in range(10) for nb in (5, 10, 15, 20)}
def draw(pi):
    out = []
    for nb in (5, 10, 15, 20):
        cnt = rng.multinomial(100, pi)
        for k in range(10):
            if cnt[k]: out.append(rng.choice(idx[(k, nb)], cnt[k]))
    return np.concatenate(out)
D, S = [], []
for _ in range(3000):
    ii = draw(np.full(10, .1)); D.append(s1[ii].mean() - s0[ii].mean()); S.append(s1[ii].mean())
D, S = np.array(D), np.array(S)
print(f"400 題的 Public：單一版本分數的抽樣標準差 {S.std():.4f}；兩版差距 平均 {D.mean():+.4f}、標準差 {D.std():.4f}；"
      f"兩版差距 ≤ −0.0029 的機率 {np.mean(D <= -0.0029):.2f}")
def em(P, a, it=200):
    pi = np.full(10, .1)
    for _ in range(it):
        Q = P * pi; Q /= Q.sum(1, keepdims=True); pi = (Q.sum(0) + a * 0.1) / (len(P) + a)
    return pi
pubP = np.load("P_pub.npy"); privP = np.load("P_priv.npy")
pi_pub, pi_priv = em(pubP, 0), em(privP, 0)
for a in (0, 200, 800, 3000):
    row = []
    for name, pi_true in (("均衡", np.full(10, .1)), ("像 public", pi_pub), ("像 private", pi_priv), ("級位多（A 以下 1.3 倍）", np.r_[np.full(4, .13), np.full(6, (1 - .52) / 6)])):
        g = []
        for _ in range(300):
            ii = draw(pi_true); P = P1[ii]; lab = labv[ii]
            pi = em(P, a); Q = P * pi; Q /= Q.sum(1, keepdims=True)
            g.append(sc(bayes_decision(Q), lab).mean() - sc(bayes_decision(P), lab).mean())
        row.append(f"{name} {np.mean(g):+.4f}±{np.std(g):.4f}")
    print(f"EM 先驗（向均勻縮 {a:4d} 題）：" + "｜".join(row))
