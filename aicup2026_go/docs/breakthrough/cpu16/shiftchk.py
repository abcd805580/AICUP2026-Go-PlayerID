import json, pickle, numpy as np, sys
sys.path.insert(0, ".")
from lab import load, questions
from src.meta_matchmaking import load_evidence, prev_evidence, model_from_params, mm_apply
from src.meta_shift import SCALARS
from src.meta_blend import test_questions
S = "scratch"
rec = json.load(open(f"{S}/brk/mm_out/mm_choice.json"))
ev = load_evidence(prev_evidence(rec)); m = model_from_params(rec["params"]); w = np.asarray(rec["shift"]["w"])
use = list(range(len(SCALARS)))
d = load(); (qf, labf, pqf), (qv, labv, pqv) = questions(d)
def post(L):
    P = np.exp(L - L.max(1, keepdims=True)); return P / P.sum(1, keepdims=True)
Pv = post(mm_apply(m, ev, "val", qv, use, w))
print(f"驗證：標籤平均 {labv.mean():.3f}  期望等級平均 {(Pv @ np.arange(10)).mean():.3f}  平均後驗 " + " ".join(f"{x:.3f}" for x in Pv.mean(0)))
for split in ("pub", "priv"):
    zt = np.load(ev[0][1][split]); qs, keys = test_questions(zt)
    P = post(mm_apply(m, ev, split, qs, use, w))
    n = np.array([len(q) for q in qs])
    print(f"{split}：期望等級平均 {(P @ np.arange(10)).mean():.3f}（均衡的話 4.5）  平均後驗 " + " ".join(f"{x:.3f}" for x in P.mean(0)))
    for nb in (5, 10, 15, 20):
        print(f"   {nb} 盤：期望等級平均 {(P[n==nb] @ np.arange(10)).mean():.3f}")
    np.save(f"P_{split}.npy", P)
# 驗證玩家：用「每級 40 題、每種盤數每級 10 題」的抽樣，期望等級平均的抽樣分布
rng = np.random.default_rng(0); nv = np.array([len(q) for q in qv]); Er = Pv @ np.arange(10)
idx = {(k, nb): np.nonzero((labv == k) & (nv == nb))[0] for k in range(10) for nb in (5, 10, 15, 20)}
sims = [np.mean([Er[rng.choice(idx[(k, nb)], 10)].mean() for k in range(10) for nb in (5, 10, 15, 20)]) for _ in range(2000)]
print(f"驗證玩家抽成均衡的 400 題：期望等級平均 {np.mean(sims):.3f} ± {np.std(sims):.3f}")
