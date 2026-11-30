"""題目層級的非線性合併（Kuboki 2025 的做法：各盤特徵平均 → LightGBM）在 k02 保留玩家上按玩家 5 折，和現在的等級共用權重比。只看。"""
import sys, json, numpy as np, lightgbm as lgb
sys.path.insert(0, '.')
from src.meta_blend import member_logits, log_softmax
from src.meta_shift import SCALARS, question_scalars, shift_bases
from src.meta_strength import apply, cv_fit
from src.meta_tied import per_player_se, score, channels, question_tensor, fit_weights, predict
from src.rank_metric import make_questions, score_matrix
S = 'scratch/'
ld = lambda p: json.load(open(p))
ck = ld(S + 'k02/mk/meta_tied_choice.json'); b = ck['best']; prev = ld(S + 'k02/shift_s90_fitK/meta_shift_choice.json')
use = [SCALARS.index(x) for x in prev['pick']['scalars']]
z = np.load(S + 'k02/feats_holdout__k02_kata_b18_ft_ho80.npz')
q, lab, pq = make_questions(z['player'], z['y'].astype(int), 40, 'test', seed=1)
n = np.array([len(x) for x in q], float)
X = z['X'].astype(np.float32)
Xq = np.stack([X[x].mean(0) for x in q]); Xs = np.stack([X[x].std(0) for x in q])
up = np.unique(pq); fmap = {p: i % 5 for i, p in enumerate(np.random.default_rng(0).permutation(up))}; fold = np.array([fmap[p] for p in pq])
# 現在的做法（交叉驗證：權重、平移都在其他折學）
F, cn = channels(z); F = F / np.asarray(ck['std']); Fq = question_tensor(F, q); u = [cn.index(k) for k in b['weights']]
Lt = np.zeros((len(q), 10))
for k in range(5):
    tr, te = fold != k, fold == k
    Lt[te] = log_softmax(predict(Fq[te], n[te], u, fit_weights(Fq[tr], lab[tr], n[tr], u, b['beta'], 0.001), b['beta']))
B7 = shift_bases(question_scalars([z], q), use)
Lt7 = cv_fit(Lt, B7, n, lab, pq, 0.0, prev['pick']['l2'], 5)
st = score(Lt7, lab)
print(f'保留玩家 {len(up)} 位 / {len(q)} 題｜等級共用權重 + 平移（交叉驗證） {st.mean():.4f}')
M = score_matrix(10)
def run(feat, name, obj='multiclass', extra=None):
    P = np.zeros((len(q), 10)); R = np.zeros(len(q))
    for k in range(5):
        tr, te = fold != k, fold == k
        if obj == 'multiclass':
            m = lgb.LGBMClassifier(n_estimators=400, learning_rate=0.03, num_leaves=15, min_child_samples=80, subsample=0.8, subsample_freq=1, colsample_bytree=0.5, reg_lambda=1.0, verbose=-1)
            m.fit(feat[tr], lab[tr]); P[te] = m.predict_proba(feat[te])
        else:
            m = lgb.LGBMRegressor(n_estimators=400, learning_rate=0.03, num_leaves=15, min_child_samples=80, subsample=0.8, subsample_freq=1, colsample_bytree=0.5, reg_lambda=1.0, verbose=-1)
            m.fit(feat[tr], lab[tr]); R[te] = m.predict(feat[te])
    if obj == 'multiclass':
        s = M[(P @ M.T).argmax(1), lab]
    else:
        s = M[np.clip(np.rint(R), 0, 9).astype(int), lab]
    print(f'  {name:40s} {s.mean():.4f}（比現在的做法 {s.mean() - st.mean():+.4f} ± {per_player_se(s - st, pq):.4f}）')
    return s
base = np.column_stack([Xq, np.log(n)])
run(base, 'LightGBM 多類別：186 維各盤平均 + log 盤數')
run(base, 'LightGBM 迴歸取整（Kuboki 的做法）', 'reg')
run(np.column_stack([base, Xs]), 'LightGBM 多類別：+ 各盤標準差')
run(np.column_stack([base, Lt7]), 'LightGBM 多類別：+ 現在的做法的 log 機率（堆疊）')
