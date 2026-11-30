"""試驗（11/19 晚上，A100）：盤面認人模型 cnnid_r05 —— 訓練時每盤看 64 手（從 r04 接著練）。

為什麼：r04 把訓練時每盤的手數從 4 改成 32（推論時看整盤一百多手），單獨 0.44 → 0.58，融合全新 8 池 +0.0198。
這裡再往整盤靠近：每盤 64 手、每批 32 盤（每步 2,048 手，和 r04 相同），從 r04 的權重接著練（優化器重新開始），
30,000 步，學習率主幹 1e-4、頭 5e-4。類別、排除的玩家（r09 的 794 位保留玩家）都和 r01～r04 相同。

用法（Colab A100，程式碼資料夾、/content/data/train 已準備好）：
    !python /content/drive/MyDrive/比賽/AICUP2026_Go/task1_embed/cnnid_run_r05.py
每 1,000 步存檔；中斷後同一行再跑會續訓。練完自動算 r09 保留玩家 17,282 盤＋新增測試集 4 包的向量（task1_embed/cnnid_r05/）。
"""
import os
import subprocess
import sys

import numpy as np
import torch

PROJ = '/content/drive/MyDrive/比賽/AICUP2026_Go'
D = f'{PROJ}/task1_embed'
OUT = f'{D}/cnnid_r05'
CK0 = f'{PROJ}/checkpoints_task1/cnnid_r04'
CK = f'{PROJ}/checkpoints_task1/cnnid_r05'
R09 = f'{PROJ}/checkpoints/r09_policy_ch192_b10_k8_sym8_180k_ho80/last.pt'
K = int(os.environ.get('R05_K', '64'))
BATCH = int(os.environ.get('R05_BATCH', '32'))
STEPS = int(os.environ.get('R05_STEPS', '30000'))
LR, LRB = 5e-4, 1e-4
CODE = os.getcwd()
sys.path.insert(0, CODE)
os.makedirs(OUT, exist_ok=True)
os.makedirs(CK, exist_ok=True)
LOG = f'{OUT}/train.log'
env = dict(os.environ, PYTHONPATH=CODE, PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True')


def run(args):
    print('>>', ' '.join(args), flush=True)
    with open(LOG, 'a', encoding='utf-8') as f:
        f.write('>> ' + ' '.join(args) + '\n')
        p = subprocess.Popen([sys.executable, '-u', '-m', 'src.task1_cnnid'] + args, cwd=CODE, env=env,
                             stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        for line in p.stdout:
            print(line, end='', flush=True)
            f.write(line)
            f.flush()
        if p.wait():
            raise SystemExit('上面那一步失敗了')


def step_of(path):
    return int(torch.load(path, map_location='cpu', weights_only=False)['step'])


def init_from_prev():
    import torch.nn as nn
    from src import task1_cnnid as tc
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    st = torch.load(f'{CK0}/last.pt', map_location='cpu', weights_only=False)
    c = st['cfg']
    games, labels, players = tc.training_set('/content/data/train', np.load(f'{D}/r09_holdout_players.npy'), int(c.get('min_games', 10)))
    p0 = np.load(f'{CK0}/players.npy')
    assert np.array_equal(players, p0), '訓練玩家（類別）和 cnnid_r04 不同'
    assert st['W'].shape[0] == players.size, 'W 的類別數不對'
    backbone, tr = tc._backbone(R09, dev)
    model = tc.build_idnet(backbone, c['hid'], c['dim'], int(tr.get('num_classes', 10))).to(dev)
    model.load_state_dict(st['model'])
    W = nn.Parameter(st['W'].to(dev).float().clone())
    bb = list(model.backbone.parameters())
    head = [p for n_, p in model.named_parameters() if not n_.startswith('backbone.')]
    wd = float(c.get('wd', 0.01))
    opt = torch.optim.AdamW([{'params': bb, 'lr': LRB, 'weight_decay': wd},
                             {'params': head, 'lr': LR, 'weight_decay': wd},
                             {'params': [W], 'lr': LR, 'weight_decay': 0.0}])
    torch.save({'model': model.state_dict(), 'W': W.data, 'opt': opt.state_dict(), 'step': 0, 'cfg': c}, f'{CK}/last.pt.tmp')
    os.replace(f'{CK}/last.pt.tmp', f'{CK}/last.pt')
    msg = (f'從 cnnid_r04（step {st["step"]}）的權重開始，優化器重新開始、step 0；'
           f'{games.size} 盤、{players.size} 位玩家；每盤 {K} 手、每批 {BATCH} 盤、{STEPS} 步')
    print(msg, flush=True)
    with open(LOG, 'a', encoding='utf-8') as f:
        f.write(msg + '\n')


if not os.path.exists(f'{CK}/last.pt'):
    init_from_prev()
run(['train', '--data', '/content/data/train', '--init', R09, '--out', CK,
     '--exclude-players', f'{D}/r09_holdout_players.npy',
     '--steps', str(STEPS), '--batch', str(BATCH), '--k', str(K), '--lr', str(LR), '--lr-backbone', str(LRB),
     '--warmup', '500', '--seed', '5', '--max-hours', '6', '--log-every', '200', '--save-every', '1000',
     '--workers', str(min(12, os.cpu_count() or 8))])
s = step_of(f'{CK}/last.pt')
if s < STEPS:
    raise SystemExit(f'只練到 step {s}（還沒到 {STEPS}）：再跑一次這一行會續訓')
run(['embed', '--ckpt', f'{CK}/last.pt', '--data', '/content/data/train', '--games', f'{D}/r09_holdout_games.npy',
     '--out', f'{OUT}/emb_r09ho.npy'])
run(['embed-tests', '--proj', PROJ, '--ckpt', f'{CK}/last.pt', '--out-dir', OUT])
print('全部完成 ->', OUT)
