"""B0（本機 CPU、真的權重）：載入、和官方前向比、實際落子的命中率與機率、段位設定有沒有作用。"""
import sys, time, numpy as np, torch
from types import SimpleNamespace
sys.path.insert(0, '.')
from src.kata_model import import_katago, load_humansl_state, build_katago, encode_meta, meta_row, KataRankPolicyNet, build_kata
from src.kata_board import replay_and_sample_kata
torch.set_num_threads(2)
config, sd = load_humansl_state('b18c384nbt-humanv0.ckpt')
print('config:', {k: config[k] for k in ('version', 'norm_kind', 'trunk_num_channels', 'mid_num_channels', 'p1_num_channels', 'activation') if k in config},
      '| blocks', len(config['block_kind']), '| metadata_encoder', config.get('metadata_encoder'), '| trunk_normless', config.get('trunk_normless'),
      '| ih', config.get('has_intermediate_head'), config.get('intermediate_head_blocks'))
kata = build_katago(config)
missing, unexpected = kata.load_state_dict(sd, strict=False)
print('缺的鍵', len(missing), list(missing)[:4], '多的鍵', len(unexpected), list(unexpected)[:4])
kata.eval()
P = '../po/test_public/'
mv = np.load(P + 'moves.npy'); off = np.load(P + 'offsets.npy'); tcol = np.load(P + 'target_color.npy')
rng = np.random.default_rng(0)
xs, idxs = [], []
for g in rng.choice(2000, 12, replace=False):
    m = mv[off[g]:off[g + 1]]
    pl = np.sort(rng.choice(np.arange(10, len(m)), 8, replace=False))
    x = replay_and_sample_kata(m, pl, 6.5)
    xs.append(x); idxs.append(m[pl] % 362)
x = torch.from_numpy(np.concatenate(xs)); idx = torch.from_numpy(np.concatenate(idxs).astype(np.int64))
ok = idx < 361
print('局面數', len(x))
def official(rank):
    row = torch.from_numpy(meta_row(rank)).view(1, -1).repeat(len(x), 1)
    with torch.no_grad():
        out = kata(x[:, 18:40], x[:, 40:59, 0, 0], input_meta=row)
    pol = out[0][0][:, 0, :]            # (N, 362)：含 pass
    return torch.log_softmax(pol, -1)
t = time.time(); lp11 = official(11); dt = time.time() - t
print(f'官方前向 {len(x)} 個局面 {dt:.0f}s')
res = {}
for rank in (1, 6, 11, 16, 21, 29):
    lp = lp11 if rank == 11 else official(rank)
    a = lp[torch.arange(len(x)), idx.clamp(max=361)][ok]
    res[rank] = a
    print(f'段位設定 {rank:2d}：實際那一手 平均 log 機率 {a.mean():.3f}（幾何平均機率 {a.mean().exp():.3f}）、是第一選擇 {(lp.argmax(1) == idx)[ok].float().mean():.3f}')
print('9 段設定 − 20 級設定 的 log 機率差：平均 %.3f、標準差 %.3f' % ((res[1] - res[29]).mean(), (res[1] - res[29]).std()))
# 我們的包裝：中性設定 11，落子只在空點上歸一化
vec = encode_meta(kata, meta_row(11))
net = KataRankPolicyNet(kata, vec, unfreeze=0).eval()
with torch.no_grad():
    blp = net.base_policy_logp(x)
    a = blp[torch.arange(len(x)), idx.clamp(max=360)][ok]
    ref = lp11[:, :361]
    # 官方是在 362 個點（含 pass、含有子的點）上歸一化；把官方的也改成只在空點上歸一化再比
    empty = x[:, 2].flatten(1) > 0.5
    ref2 = torch.log_softmax(ref.masked_fill(~empty, -1e9), -1)
    print('包裝後的落子 log 機率 和 官方（同樣只看空點）最大差：%.2e' % float((blp - ref2)[empty].abs().max()))
    print(f'包裝後：實際那一手 平均 log 機率 {a.mean():.3f}、是第一選擇 {(blp.argmax(1) == idx)[ok].float().mean():.3f}；官方機率落在非空點或 pass 的比例 {1 - float(torch.exp(ref).masked_fill(~empty, 0).sum(1).mean()):.4f}')
    d = net.details(x)
    print('details：top1', float(d['top1'].mean()), 'ent', float(d['ent'].mean()), 'lik 平均', float(d['lik'].mean()))
