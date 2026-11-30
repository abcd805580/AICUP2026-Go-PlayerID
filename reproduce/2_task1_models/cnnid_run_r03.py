"""競賽一（11/13 下午）：盤面認人模型 cnnid_r03 = cnnid_r02（90,000 步）接著練到 150,000 步。
r01 -> r02 單獨分數 0.372 -> 0.438、四訊號誠實 +0.009，還在進步，所以再多練 60,000 步。
設定和 r02 相同（每批 256 盤 × 4 手）；學習率接著走同一條餘弦（90,000/150,000 處，約原本的 0.35 倍）降到 0；
抽盤順序換種子（--seed 3），不重走 r02 第一輪的順序。r02 的檔案不動。
練完算向量：r09 保留玩家 17,282 盤＋新增測試集 4 個打包目錄，放在 task1_embed/cnnid_r03/，訓練紀錄在同資料夾的 train.log。
每 1,000 步存檔，中斷後再跑同一行會續訓。

    !python /content/drive/MyDrive/比賽/AICUP2026_Go/task1_embed/cnnid_run_r03.py
"""
import os, shutil, subprocess, sys
PROJ = '/content/drive/MyDrive/比賽/AICUP2026_Go'
CODE, D = f'{PROJ}/code', f'{PROJ}/task1_embed'
OUT = f'{D}/cnnid_r03'
CK0 = f'{PROJ}/checkpoints_task1/cnnid_r02'
CK = f'{PROJ}/checkpoints_task1/cnnid_r03'
R09 = f'{PROJ}/checkpoints/r09_policy_ch192_b10_k8_sym8_180k_ho80/last.pt'
START, STEPS = 90000, 150000
env = dict(os.environ, PYTHONPATH=CODE)
os.makedirs(OUT, exist_ok=True)
os.makedirs(CK, exist_ok=True)
LOG = f'{OUT}/train.log'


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
    import torch
    return int(torch.load(path, map_location='cpu', weights_only=False)['step'])


if not os.path.exists(f'{CK}/last.pt'):
    s0 = step_of(f'{CK0}/last.pt')
    assert s0 == START, f'r02 的 last.pt 是 step {s0}，預期 {START}'
    shutil.copy2(f'{CK0}/last.pt', f'{CK}/last.pt.tmp')
    os.replace(f'{CK}/last.pt.tmp', f'{CK}/last.pt')
    print(f'已把 r02（step {START}）複製到 cnnid_r03/，從這裡接著練', flush=True)
run(['train', '--data', '/content/data/train', '--init', R09, '--out', CK, '--exclude-players', f'{D}/r09_holdout_players.npy',
     '--steps', str(STEPS), '--batch', '256', '--k', '4', '--seed', '3', '--max-hours', '8', '--log-every', '1000',
     '--workers', str(min(12, os.cpu_count() or 8))])
s = step_of(f'{CK}/last.pt')
if s < STEPS:
    raise SystemExit(f'只練到 step {s}（還沒到 {STEPS}）：再跑一次這一行會續訓')
run(['embed', '--ckpt', f'{CK}/last.pt', '--data', '/content/data/train', '--games', f'{D}/r09_holdout_games.npy',
     '--out', f'{OUT}/emb_r09ho.npy'])
run(['embed-tests', '--proj', PROJ, '--ckpt', f'{CK}/last.pt', '--out-dir', OUT])
print('全部完成 ->', OUT)
