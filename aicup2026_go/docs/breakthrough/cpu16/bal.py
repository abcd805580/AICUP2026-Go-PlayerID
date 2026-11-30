import pickle, numpy as np, sys, csv
sys.path.insert(0, ".")
from lab import load, questions
from src.rank_metric import bayes_decision, LEVEL_ORDER
from src.meta_blend import test_questions
S = "scratch"
d = load(); (qf, labf, pqf), (qv, labv, pqv) = questions(d)
b = pickle.load(open("base.pkl", "rb"))
P = np.exp(b["Lv"] - b["Lv"].max(1, keepdims=True)); P /= P.sum(1, keepdims=True)
dec = bayes_decision(P); nv = np.array([len(q) for q in qv])
sub = {r[0]: LEVEL_ORDER.index(r[1]) for r in list(csv.reader(open(f"{S}/brk/mm_out/sub_mm.csv")))[1:]}
LV = LEVEL_ORDER
for split, pre in (("public", "pub"), ("private", "priv")):
    zt = np.load(f"{S}/k02/feats_test_{split}__k02_kata_b18_ft_ho80.npz")
    qs, keys = test_questions(zt)
    n = np.array([len(q) for q in qs]); pred = np.array([sub[k] for k in keys])
    obs = np.bincount(pred, minlength=10)
    print(f"== {split}: 題數 {len(pred)}  盤數分布 {dict(zip(*np.unique(n, return_counts=True)))}")
    print("  預測各級題數：" + " ".join(f"{LV[k]} {obs[k]}" for k in range(10)))
    for nb in (5, 10, 15, 20):
        print(f"   {nb:2d} 盤：" + " ".join(f"{np.bincount(pred[n==nb], minlength=10)[k]:3d}" for k in range(10)))
    # 模擬：真的每級 40 題（每種盤數每級 10 題）vs 等級隨機
    rng = np.random.default_rng(0)
    idx = {(k, nb): np.nonzero((labv == k) & (nv == nb))[0] for k in range(10) for nb in (5, 10, 15, 20)}
    def sim(cnt_fn, T=2000):
        out = []
        for _ in range(T):
            pp = []
            for nb in (5, 10, 15, 20):
                cnt = cnt_fn()
                for k in range(10):
                    pp.append(dec[rng.choice(idx[(k, nb)], cnt[k])])
            out.append(np.bincount(np.concatenate(pp), minlength=10))
        return np.array(out)
    bal = sim(lambda: np.full(10, 10))
    rnd = sim(lambda: rng.multinomial(100, np.full(10, .1)))
    mu = bal.mean(0)
    stat = lambda c: (((c - mu) ** 2) / mu).sum(-1)
    so, sb, sr = stat(obs), stat(bal), stat(rnd)
    print("  均衡時預期：" + " ".join(f"{LV[k]} {mu[k]:.1f}" for k in range(10)))
    print(f"  偏離統計量：測試 {so:.1f}｜真的均衡時 中位數 {np.median(sb):.1f}、95% {np.quantile(sb, .95):.1f}、測試以上的比例 {np.mean(sb >= so):.3f}"
          f"｜等級隨機時 中位數 {np.median(sr):.1f}、測試以下的比例 {np.mean(sr <= so):.3f}")
