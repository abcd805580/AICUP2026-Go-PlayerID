"""對局配對的階層模型（Matchmaking-aware hierarchical model）——只有 6 個參數：
  目標自己的落子：每位玩家一個共用的偏移 b（離散 −3…+3 級，先驗寬 σ_b），每盤證據 τ_t·T_g(r+b)，對 b 積分
                 → 盤數再多也分不出「r」和「r+b」，自己的證據自然飽和
  對手的落子：每盤對手的等級 o_g 各自獨立，o_g − r 服從配對核（寬 σ_m，讓先時中心挪 ±δ），對 o_g 積分
                 → 每盤獨立，盤數越多越準
  log P(r) = Σ_g log Σ_o K(o−r) exp(τ_o·O_g(o)) + log Σ_b p(b) exp(Σ_g τ_t·T_g(r+b)) + 截距
T_g、O_g：k02 的每盤證據，用 k02 合併權重裡目標／對手那幾個通道的組合。保留玩家按玩家 5 折學參數，驗證玩家誠實計分。只看。"""
import json, sys, numpy as np, torch
sys.path.insert(0, '.')
from src.meta_blend import blend, member_logits, log_softmax
from src.meta_shift import SCALARS, question_scalars, shift_bases
from src.meta_strength import apply, cv_fit, fit_theta, nll_of
from src.meta_tied import channels, per_player_se, score
from src.rank_metric import make_questions
torch.set_default_dtype(torch.float32); torch.set_num_threads(2)
S = 'scratch/'
ld = lambda p: json.load(open(p))
ck = ld(S + 'k02/mk/meta_tied_choice.json'); bw = ck['best']['weights']
prev = ld(S + 'k02/shift_s90_fitK/meta_shift_choice.json'); use = [SCALARS.index(x) for x in prev['pick']['scalars']]; w7 = np.asarray(prev['pick']['w'], float); l2s = prev['pick']['l2']
LV = np.arange(10); D = np.arange(-3, 4)

def per_game(z):
    F, cn = channels(z); F = F / np.asarray(ck['std'])
    T = sum(w * F[:, :, cn.index(c)] for c, w in bw.items() if c.startswith('t_'))
    O = sum(w * F[:, :, cn.index(c)] for c, w in bw.items() if c.startswith('o_'))
    nm = [str(x) for x in z['names']]; X = z['X']
    hd = (X[:, nm.index('hd1')] > 0.5) * np.where(X[:, nm.index('black')] > 0.5, 1.0, -1.0)   # +1 目標執黑讓先（對手較強）
    return T, O, hd

def pack(T, O, hd, qs, G=None):
    """遊戲層級的張量 + 題目×盤 的稀疏矩陣（同一盤在不同題目裡只算一次）。"""
    rows = np.concatenate([np.full(len(x), i) for i, x in enumerate(qs)]); cols = np.concatenate(qs)
    A = torch.sparse_coo_tensor(np.vstack([rows, cols]), np.ones(len(rows), np.float32), (len(qs), len(T))).coalesce()
    f = lambda a: torch.tensor(np.asarray(a), dtype=torch.float32)
    return [f(T), f(O), f(hd), A]

class MM(torch.nn.Module):
    def __init__(s, hier=True, mm=True, hd=True, gam=False):
        super().__init__(); s.hier, s.mm, s.hd, s.gam = hier, mm, hd, gam
        s.g = torch.nn.Parameter(torch.tensor(0.0))
        s.lt = torch.nn.Parameter(torch.tensor(0.0)); s.lo = torch.nn.Parameter(torch.tensor(0.0))
        s.lsb = torch.nn.Parameter(torch.tensor(0.0)); s.lsm = torch.nn.Parameter(torch.tensor(0.0))
        s.dk = torch.nn.Parameter(torch.tensor(0.3)); s.dd = torch.nn.Parameter(torch.tensor(0.7))
        s.bias = torch.nn.Parameter(torch.zeros(10))
    def forward(s, T, O, H, A):
        tt, to = torch.exp(s.lt), torch.exp(s.lo)
        lv = torch.arange(10.)
        if s.mm:
            delta = torch.where(lv < 4, s.dk, s.dd) if s.hd else torch.zeros(10)
            d = lv[None, :] - lv[:, None]                                   # [r, o] = o − r
            cen = H[:, None, None] * delta[None, :, None]                   # (games, r, 1)
            logK = -0.5 * ((d[None] - cen) / torch.exp(s.lsm)) ** 2
            logK = logK - torch.logsumexp(logK, -1, keepdim=True)
            opp = torch.logsumexp(logK + to * O[:, None, :], -1)            # (games, r)
        else:
            opp = to * O
        oppq = torch.sparse.mm(A, opp)
        St = tt * torch.sparse.mm(A, T)
        if s.hier:
            Dt = torch.arange(-3., 4.)
            lp = -0.5 * (Dt / torch.exp(s.lsb)) ** 2; lp = lp - torch.logsumexp(lp, 0)
            idx = (lv[:, None] + Dt[None, :]).clamp(0, 9).long()
            own = torch.logsumexp(St[:, idx] + lp[None, None, :], -1)
        else:
            own = St
        tot = own + oppq
        if s.gam:
            nq = torch.sparse.sum(A, 1).to_dense()[:, None]
            tot = tot * nq ** s.g
        return torch.log_softmax(tot + s.bias, -1)

def sub(data, rows):
    T, O, H, A = data
    Ad = A.to_dense() if False else None
    idx = torch.tensor(rows)
    A2 = torch.index_select(A, 0, idx).coalesce()
    return [T, O, H, A2]

def fit(model, data, lab, iters=100):
    opt = torch.optim.LBFGS(model.parameters(), max_iter=iters, line_search_fn='strong_wolfe'); y = torch.tensor(lab)
    def cl():
        opt.zero_grad(); loss = torch.nn.functional.nll_loss(model(*data), y) + 1e-3 * (model.bias ** 2).sum(); loss.backward(); return loss
    opt.step(cl); return model

z = np.load(S + 'k02/feats_holdout__k02_kata_b18_ft_ho80.npz')
q, lab, pq = make_questions(z['player'], z['y'].astype(int), 40, 'test', seed=1)
n = np.array([len(x) for x in q], float)
T, O, hd = per_game(z); data = pack(T, O, hd, q)
up = np.unique(pq); fmap = {p: i % 5 for i, p in enumerate(np.random.default_rng(0).permutation(up))}; fold = np.array([fmap[p] for p in pq])
B7 = shift_bases(question_scalars([z], q), use)
L0 = np.zeros((len(q), 10))
from src.meta_tied import question_tensor, fit_weights, predict
F, cn = channels(z); F = F / np.asarray(ck['std']); Fq = question_tensor(F, q); u6 = [cn.index(c) for c in bw]
for k in range(5):
    tr, te = fold != k, fold == k
    L0[te] = log_softmax(predict(Fq[te], n[te], u6, fit_weights(Fq[tr], lab[tr], n[tr], u6, 0.25, 0.001), 0.25))
s0 = score(L0, lab); s0s = score(cv_fit(L0, B7, n, lab, pq, 0.0, l2s, 5), lab)
NS = (5, 10, 15, 20)
print(f'保留玩家 {len(up)} 位 / {len(q)} 題')
print(f'  現在的線性合併（6 權重 + β）          {s0.mean():.4f}  對數損失 {nll_of(L0, lab):.4f}｜加平移 {s0s.mean():.4f}')
VAR = {'階層 + 配對 + 讓先（完整）': dict(), '完整 + 盤數溫度 γ': dict(gam=True)}
full = {}
for name, kw in VAR.items():
    L = np.zeros((len(q), 10))
    for k in range(5):
        tr, te = np.nonzero(fold != k)[0], np.nonzero(fold == k)[0]
        m = fit(MM(**kw), sub(data, tr), lab[tr])
        with torch.no_grad(): L[te] = m(*sub(data, te)).numpy()
    s = score(L, lab); ss = score(cv_fit(L, B7, n, lab, pq, 0.0, l2s, 5), lab)
    print(f'  {name:26s} {s.mean():.4f}（比線性 {s.mean() - s0.mean():+.4f} ± {per_player_se(s - s0, pq):.4f}） 對數損失 {nll_of(L, lab):.4f}｜加平移 {ss.mean():.4f}（{ss.mean() - s0s.mean():+.4f} ± {per_player_se(ss - s0s, pq):.4f}）  ' + ' '.join(f'{k}盤 {ss[n == k].mean():.3f}' for k in NS))
    if not kw:
        m = fit(MM(), data, lab); full['m'] = m; mg = fit(MM(gam=True), data, lab); full['mg'] = mg; print('     γ = %.3f' % mg.g.item())
        print('     參數：τ_t %.3f τ_o %.3f σ_b %.2f 級 σ_m %.2f 級 δ(級位) %.2f δ(段位) %.2f' % (np.exp(m.lt.item()), np.exp(m.lo.item()), np.exp(m.lsb.item()), np.exp(m.lsm.item()), m.dk.item(), m.dd.item()))
# 驗證玩家：只用 k02（模型 vs 線性），以及換掉四個合併裡的 k02
mem = [('r10/m6', 'r10/feats_val__r06_policy_ch192_b10_k8_sym8_180k.npz'), ('r10/m10', 'r10/feats_val__r10_policy_ch256_b12_k8_sym8_240k.npz'),
       ('r10/m10', 'r11/feats_val__r11_policy_ch256_b12_k8_sym8_240k_wd5e-4.npz'), ('k02/mk', 'k02/feats_val__k02_kata_b18_ft_ho80.npz')]
zs = [np.load(S + f) for _, f in mem]; cs = [ld(S + c + '/meta_tied_choice.json') for c, _ in mem]
qv, labv, pqv = make_questions(zs[0]['player'], zs[0]['y'].astype(int), 80, 'test', seed=int(zs[0]['seed']) + 1009)
nv = np.array([len(x) for x in qv], float); B7v = shift_bases(question_scalars(zs, qv), use)
Lm = [member_logits(c, zz, qv) for c, zz in zip(cs, zs)]
cur = score(apply(blend(Lm, prev['weights']), B7v, nv, 0.0, w7), labv)
with torch.no_grad(): Lk = full['m'](*pack(*per_game(zs[3]), qv)).numpy()
with torch.no_grad(): Lh = full['m'](*data).numpy()
th = fit_theta(Lh, B7, n, lab, 0.0, l2s)
k02lin = score(apply(Lm[3], B7v, nv, 0.0, w7), labv)
print(f'\n驗證玩家 {len(np.unique(pqv))} 位：現在交的 {cur.mean():.4f}；只用 k02 線性 + 平移 {k02lin.mean():.4f}')
s = score(apply(Lk, B7v, nv, 0.0, th), labv)
print(f'  只用 k02、換成階層模型 + 平移 {s.mean():.4f}（比 k02 線性 {s.mean() - k02lin.mean():+.4f} ± {per_player_se(s - k02lin, pqv):.4f}；比現在交的 {s.mean() - cur.mean():+.4f} ± {per_player_se(s - cur, pqv):.4f}）')
s = score(apply(blend(Lm[:3] + [Lk], prev['weights']), B7v, nv, 0.0, th), labv)
with torch.no_grad(): Lkg = full['mg'](*pack(*per_game(zs[3]), qv)).numpy(); Lhg = full['mg'](*data).numpy()
thg = fit_theta(Lhg, B7, n, lab, 0.0, l2s)
s = score(apply(Lkg, B7v, nv, 0.0, thg), labv)
print(f'  只用 k02、階層模型 + γ + 平移 {s.mean():.4f}（比現在交的 {s.mean() - cur.mean():+.4f} ± {per_player_se(s - cur, pqv):.4f}）')
for sd in (11, 22, 33):
    qv2, labv2, pqv2 = make_questions(zs[0]['player'], zs[0]['y'].astype(int), 80, 'test', seed=sd)
    nv2 = np.array([len(x) for x in qv2], float); B7v2 = shift_bases(question_scalars(zs, qv2), use)
    Lm2 = [member_logits(c, zz, qv2) for c, zz in zip(cs, zs)]
    cur2 = score(apply(blend(Lm2, prev['weights']), B7v2, nv2, 0.0, w7), labv2)
    with torch.no_grad(): Lk2 = full['m'](*pack(*per_game(zs[3]), qv2)).numpy()
    s2 = score(apply(Lk2, B7v2, nv2, 0.0, th), labv2)
    print(f'  另一組抽題（種子 {sd}）：現在交的 {cur2.mean():.4f}，k02 階層 + 平移 {s2.mean():.4f}（{s2.mean() - cur2.mean():+.4f} ± {per_player_se(s2 - cur2, pqv2):.4f}）')
print(f'  四個合併、k02 換成階層模型 + 平移 {s.mean():.4f}（比現在交的 {s.mean() - cur.mean():+.4f} ± {per_player_se(s - cur, pqv):.4f}）')
