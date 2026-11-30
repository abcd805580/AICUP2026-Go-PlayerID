"""競賽一（11/13）：看得到盤面的同一人判定模型 cnnid_r01（src/task1_cnnid.py），從競賽二的 r09 接著練、改成認人。
訓練玩家 = 完整訓練集排除 r09 的 794 位保留玩家；每盤隨機 8 手（目標玩家、第 10 手起、8 種旋轉翻轉隨機），每批 128 盤，30,000 步。
練完算向量：r09 保留玩家 17,282 盤（本機驗證用）＋新增測試集 4 個打包目錄，都放在 task1_embed/cnnid_r01/，訓練紀錄在同資料夾的 train.log。
每 1,000 步存檔，中斷後再跑同一行會續訓。

    !python /content/drive/MyDrive/比賽/AICUP2026_Go/task1_embed/cnnid_run.py
"""
import os, subprocess, sys
PROJ = '/content/drive/MyDrive/比賽/AICUP2026_Go'
CODE, D = f'{PROJ}/code', f'{PROJ}/task1_embed'
OUT = f'{D}/cnnid_r01'
CK = f'{PROJ}/checkpoints_task1/cnnid_r01'
R09 = f'{PROJ}/checkpoints/r09_policy_ch192_b10_k8_sym8_180k_ho80/last.pt'
STEPS = 30000
env = dict(os.environ, PYTHONPATH=CODE)
os.makedirs(OUT, exist_ok=True)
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


run(['train', '--data', '/content/data/train', '--init', R09, '--out', CK, '--exclude-players', f'{D}/r09_holdout_players.npy',
     '--steps', str(STEPS), '--max-hours', '7', '--log-every', '500', '--workers', str(min(12, os.cpu_count() or 8))])
s = step_of(f'{CK}/last.pt')
if s < STEPS:
    raise SystemExit(f'只練到 step {s}（還沒到 {STEPS}）：再跑一次這一行會續訓')
run(['embed', '--ckpt', f'{CK}/last.pt', '--data', '/content/data/train', '--games', f'{D}/r09_holdout_games.npy',
     '--out', f'{OUT}/emb_r09ho.npy'])
run(['embed-tests', '--proj', PROJ, '--ckpt', f'{CK}/last.pt', '--out-dir', OUT])
print('全部完成 ->', OUT)
