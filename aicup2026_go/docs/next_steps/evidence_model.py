"""合併證據的模型結構：目標玩家的證據（同一個人，各盤的偏差是同一個）和對手的證據（每盤不同人，各盤獨立）分開處理。
A. 兩邊各自的盤數指數：logit = n^βt·T + n^βo·O（現在是共用 n^0.25）
B. 對手那邊改成「每盤先算機率，再乘起來」的混合模型：Σ_g log Σ_j M[k,j]·p_g(j)（M = 標籤 k 的玩家，對手看起來像 j 級的機率）
全部在保留玩家（r09 特徵）上學、驗證玩家（r10 特徵）上算分；單一模型，和 r10+保留玩家權重（0.6856）比。"""
import json, sys, numpy as np, torch
sys.path.insert(0, '.')
from src.meta_blend import log_softmax
from src.meta_tied import channels, fit_weights, predict, question_tensor, score, per_player_se
from src.rank_metric import make_questions
torch.set_num_threads(4)
S = 'scratch/'; D = S + 'r10/'
R10 = 'r10_policy_ch256_b12_k8_sym8_240k'
zh = np.load(S + 'shift/feats_holdout__r09_f16copy.npz'); zv = np.load(D + f'feats_val__{R10}.npz')
Fh, cn = channels(zh); sd = Fh.reshape(-1, Fh.shape[2]).std(0) + 1e-9; Fh = Fh / sd; Fv = channels(zv)[0] / sd
iT = [cn.index('t_lp'), cn.index('t_likc')]; iO = [cn.index('o_lp'), cn.index('o_likc')]
yh, ph = zh['y'].astype(int), zh['player']; yv, pv = zv['y'].astype(int), zv['player']
qh, labh, pqh = make_questions(ph, yh, 12, 'test', seed=1); nh = np.array([len(q) for q in qh], float)
qv, labv, pqv = make_questions(pv, yv, 80, 'test', seed=int(zv['seed']) + 1009); nv = np.array([len(q) for q in qv], float)
Qh, Qv = question_tensor(Fh, qh), question_tensor(Fv, qv)
USE = iT[:1] + iO[:1] + iT[1:] + iO[1:]
w0 = fit_weights(Qh, labh, nh, USE, 0.25, 1e-3); s0 = score(predict(Qv, nv, USE, w0, 0.25), labv)
nll = lambda L, lab: float(-log_softmax(L)[np.arange(len(lab)), lab].mean())
print(f'[題目數 保留 {len(qh)}／驗證 {len(qv)}] 基準（共用 n^0.25，4 個權重）：驗證 {s0.mean():.4f}；保留玩家對數損失 {nll(predict(Qh, nh, USE, w0, 0.25), labh):.4f}')
up = np.unique(pqh); fold = {p: i % 5 for i, p in enumerate(np.random.default_rng(0).permutation(up))}; fq = np.array([fold[p] for p in pqh])

rows = [(float('nan'), 0.25, 0.25, 0, 0, 0, 0)]; bestA = rows[0]
print('\n== B. 對手每盤先變成機率再相乘（混合模型），目標那邊維持合併後一個證據 ==')
def pack(F, qs):
    """(題, 20, 10, 通道) 補零 + 遮罩"""
    Q = len(qs); X = np.zeros((Q, 20, 10, F.shape[2]), np.float32); M = np.zeros((Q, 20), np.float32)
    for i, q in enumerate(qs):
        X[i, :len(q)] = F[q]; M[i, :len(q)] = 1
    return torch.tensor(X), torch.tensor(M)
Xh, Mh = pack(Fh[:, :, iT + iO], qh); Xv, Mv = pack(Fv[:, :, iT + iO], qv)
kk = torch.arange(10.0)
class Mix(torch.nn.Module):
    def __init__(s):
        super().__init__()
        s.wt = torch.nn.Parameter(torch.tensor([1.0, 0.5])); s.wo = torch.nn.Parameter(torch.tensor([2.0, 3.0]))
        s.log_sig = torch.nn.Parameter(torch.zeros(10)); s.bias = torch.nn.Parameter(torch.zeros(10))       # 每個標籤等級：對手看起來的等級的分布（位置、寬度）
        s.bt = torch.nn.Parameter(torch.tensor(0.0)); s.gam = torch.nn.Parameter(torch.tensor(0.0)); s.c = torch.nn.Parameter(torch.zeros(10))
        s.eps = torch.nn.Parameter(torch.tensor(-3.0))                                                       # 每盤有一點機率是「跟誰下都有可能」（離群的盤）
    def forward(s, X, M):
        n = M.sum(1)
        T = (X[..., :2] @ s.wt * M[:, :, None]).sum(1) / n[:, None] * (n ** torch.sigmoid(s.bt))[:, None]   # (題, 10)
        Eo = X[..., 2:] @ s.wo                                                                               # (題, 20, 10)：這盤的對手像 j 級的證據
        pg = torch.softmax(Eo, -1)
        Mkj = torch.softmax(-((kk[None, :] - kk[:, None] - s.bias[:, None]) ** 2) / (2 * torch.exp(s.log_sig)[:, None] ** 2 + 1e-4), 1)   # (k, j)
        e = torch.sigmoid(s.eps); Mkj = (1 - e) * Mkj + e / 10
        lg = torch.log(pg @ Mkj.T + 1e-12)                                                                   # (題, 20, k)
        O = (lg * M[:, :, None]).sum(1) * torch.exp(s.gam)
        return s.c + T + O
def train(X, M, lab, steps=400, seed=0):
    torch.manual_seed(seed); m = Mix(); opt = torch.optim.Adam(m.parameters(), lr=0.05); y = torch.tensor(lab)
    for t in range(steps):
        opt.zero_grad(); l = torch.nn.functional.cross_entropy(m(X, M), y) + 1e-3 * (m.c ** 2).sum(); l.backward(); opt.step()
    return m
tr, te = torch.tensor(fq != 0), torch.tensor(fq == 0); m = train(Xh[tr], Mh[tr], labh[fq != 0], steps=250)
with torch.no_grad(): cvte = m(Xh[te], Mh[te]).numpy()
wb = fit_weights(Qh[fq != 0], labh[fq != 0], nh[fq != 0], USE, 0.25, 1e-3); bte = predict(Qh[fq == 0], nh[fq == 0], USE, wb, 0.25)
print(f'  保留玩家（4 折學、1 折看）：對數損失 混合 {nll(cvte, labh[fq == 0]):.4f} vs 基準 {nll(bte, labh[fq == 0]):.4f}｜分數 {score(cvte, labh[fq == 0]).mean():.4f} vs {score(bte, labh[fq == 0]).mean():.4f}', flush=True)
m = train(Xh, Mh, labh, steps=250)
with torch.no_grad(): Lv = m(Xv, Mv).numpy(); Lhh = m(Xh, Mh).numpy()
s = score(Lv, labv)
print(f'  驗證 {s.mean():.4f}（比基準 {s.mean() - s0.mean():+.4f} ± {per_player_se(s - s0, pqv):.4f}）')
print(f'  學到的：目標盤數指數 {float(torch.sigmoid(m.bt)):.2f}、對手相乘後的縮放 {float(torch.exp(m.gam)):.2f}、離群機率 {float(torch.sigmoid(m.eps)):.3f}、'
      f'對手分布寬度（級）{np.round(torch.exp(m.log_sig).detach().numpy(), 2)}、位置 {np.round(m.bias.detach().numpy(), 2)}')
for g in (5, 10, 15, 20):
    mk = nv == g; print(f'    {g:2d} 盤：{s[mk].mean():.4f}（基準 {s0[mk].mean():.4f}，{s[mk].mean() - s0[mk].mean():+.4f}）')

# 換到別的模型的驗證特徵上（同一組在 r09 保留玩家上學到的參數）
R6, R11 = 'r06_policy_ch192_b10_k8_sym8_180k', 'r11_policy_ch256_b12_k8_sym8_240k_wd5e-4'
out = {'Lv_r10': Lv, 'base_r10': predict(Qv, nv, USE, w0, 0.25)}
for nm, path in (('r06', D + f'feats_val__{R6}.npz'), ('r11', S + f'r11/feats_val__{R11}.npz')):
    z2 = np.load(path); F2 = channels(z2)[0] / sd; Q2 = question_tensor(F2, qv); X2, M2 = pack(F2[:, :, iT + iO], qv)
    with torch.no_grad(): L2 = m(X2, M2).numpy()
    b2 = predict(Q2, nv, USE, w0, 0.25); sb, sm_ = score(b2, labv), score(L2, labv)
    print(f'  {nm}：基準（同一組 4 個權重）{sb.mean():.4f} → 混合 {sm_.mean():.4f}（{sm_.mean() - sb.mean():+.4f} ± {per_player_se(sm_ - sb, pqv):.4f}）；'
          + '、'.join(f'{g} 盤 {sm_[nv == g].mean() - sb[nv == g].mean():+.4f}' for g in (5, 10, 15, 20)))
    out[f'Lv_{nm}'] = L2; out[f'base_{nm}'] = b2
np.savez(S + 'next/evidence_out.npz', labv=labv, pqv=pqv, nv=nv, **out)
