import pickle, numpy as np, sys
sys.path.insert(0, ".")
from lab import load, questions
from src.rank_metric import bayes_decision
d = load(); (qf, labf, pqf), (qv, labv, pqv) = questions(d)
b = pickle.load(open("base.pkl", "rb"))
LV = "D C B A 1D 2D 3D 4D 5D 6D".split()
for nm, L, lab, pq, qs in (("保留(CV)", b["Lcv"], labf, pqf, qf), ("驗證", b["Lv"], labv, pqv, qv)):
    P = np.exp(L - L.max(1, keepdims=True)); P /= P.sum(1, keepdims=True)
    dec = bayes_decision(P); err = dec - lab
    s = np.where(err == 0, 1, np.where(abs(err) == 1, np.exp(-1), 0))
    print(f"== {nm}: 分數 {s.mean():.4f}  完全對 {np.mean(err==0):.3f}  差一級 {np.mean(abs(err)==1):.3f}  差兩級以上 {np.mean(abs(err)>=2):.3f}")
    print("  各等級分數：" + " ".join(f"{LV[k]} {s[lab==k].mean():.3f}" for k in range(10)))
    print("  各等級猜高／猜低：" + " ".join(f"{LV[k]} {np.mean(err[lab==k]>0):.2f}/{np.mean(err[lab==k]<0):.2f}" for k in range(10)))
    n = np.array([len(q) for q in qs])
    print("  各盤數：" + " ".join(f"{k}盤 {s[n==k].mean():.3f}" for k in (5,10,15,20)))
    # 校準：真等級機率
    pt = P[np.arange(len(lab)), lab]
    mx = P.max(1)
    for lo, hi in ((0,.3),(.3,.45),(.45,.6),(.6,.8),(.8,1.01)):
        sel = (mx>=lo)&(mx<hi)
        print(f"  最大機率 {lo:.2f}-{hi:.2f}: 題數 {sel.mean():.3f}  argmax 命中 {np.mean(P[sel].argmax(1)==lab[sel]):.3f}  平均最大機率 {mx[sel].mean():.3f}")
    # 玩家層級：平均期望等級 − 標籤
    Er = (P * np.arange(10)).sum(1)
    up = np.unique(pq)
    res = np.array([Er[pq==p].mean() - lab[pq==p][0] for p in up])
    plab = np.array([lab[pq==p][0] for p in up])
    print(f"  玩家層級（{len(up)} 位）：期望等級 − 標籤 平均 {res.mean():+.3f}  標準差 {res.std():.3f}  |差|>0.5 {np.mean(abs(res)>.5):.2f}  >1 {np.mean(abs(res)>1):.2f}")
    print("  每級玩家偏差平均：" + " ".join(f"{LV[k]} {res[plab==k].mean():+.2f}" for k in range(10)))
    # 每位玩家內各題的分數變化（玩家層級 vs 題目層級）
    ps = np.array([s[pq==p].mean() for p in up])
    print(f"  玩家平均分數的分布：<0.4 {np.mean(ps<.4):.2f}  0.4-0.7 {np.mean((ps>=.4)&(ps<.7)):.2f}  >=0.9 {np.mean(ps>=.9):.2f}")
