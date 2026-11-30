"""Colab 一格跑完（11/20，A100）：cnnid_r06（每盤 96 手）→ 12 池評估 → kpers3（選項特徵加認人主幹）→ 12 池 → 和 v2026-11-19c 比。
在程式碼資料夾執行（程式碼 v2026-11-19c）：  import os; os.chdir(CODE)  然後  !python {PROJ}/task1_embed/run_r06_pm3.py
紀錄同時寫到 Drive task1_embed/r06pm3.log。每一段都能續跑：中斷後同一格再按一次，做完的會跳過、訓練會續訓。
"""
import os
import subprocess
import sys
import time

PROJ = '/content/drive/MyDrive/比賽/AICUP2026_Go'
KE = f'{PROJ}/task1_embset'
EV = f'{KE}/embset_eval_colab_v3.py'
NEW = f'{PROJ}/task1_embed/cnnid_r06/emb_r09ho.npy'
OUT6 = f'{KE}/eval_cnn6'
PM3 = f'{PROJ}/task1_kpers/pm3'
LOG = f'{PROJ}/task1_embed/r06pm3.log'
NAMES = [f'{t}{i}' for t in ('orig', 'n91', 'n92') for i in range(4)]


def sh(cmd, env=None):
    print('>>', ' '.join(cmd), flush=True)
    with open(LOG, 'a', encoding='utf-8') as f:
        f.write('>> ' + ' '.join(cmd) + '\n')
        p = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        for line in p.stdout:
            print(line, end='', flush=True)
            f.write(line)
            f.flush()
        return p.wait()


def note(msg):
    print(msg, flush=True)
    with open(LOG, 'a', encoding='utf-8') as f:
        f.write(msg + '\n')


note(f'===== {time.strftime("%Y-%m-%d %H:%M:%S")} run_r06_pm3 =====')
sh(['nvidia-smi', '--query-gpu=name,memory.total', '--format=csv'])
t0 = time.time()
os.makedirs('/content/data/train', exist_ok=True)
if sh(['cp', '-ru', f'{PROJ}/packed/train/.', '/content/data/train/']):
    raise SystemExit('複製訓練資料失敗')
note(f'訓練資料已複製（{time.time() - t0:.0f}s）')

# 1) cnnid_r06：訓練 → 保留玩家向量 → 新增測試集向量
if sh([sys.executable, '-u', f'{PROJ}/task1_embed/cnnid_run_r06.py']):
    raise SystemExit('cnnid_r06 沒有跑完；同一格再跑一次會續訓')
if not os.path.exists(NEW):
    raise SystemExit(f'找不到 {NEW}')

# 2) r06 的 12 池評估（CPU，12 池平行）
if all(os.path.exists(f'{OUT6}/{n}.npz') for n in NAMES):
    note('eval_cnn6 已有 12 池，跳過')
else:
    env = dict(os.environ, CNN_NEW=NEW, EVAL_OUT=OUT6, SETK_LOCAL='/content/cnn6_in.npz')
    if sh([sys.executable, '-u', EV, PROJ, 'prep'], env=env):
        raise SystemExit('prep 失敗')
    t0 = time.time()
    ps = [(t, i, subprocess.Popen([sys.executable, '-u', EV, PROJ, 'pool', t, str(i)], env=env,
                                  stdout=open(f'/content/cnn6_{t}{i}.log', 'w'), stderr=subprocess.STDOUT))
          for t in ('orig', 'n91', 'n92') for i in range(4)]
    codes = [p.wait() for _, _, p in ps]
    note(f'12 池完成（{time.time() - t0:.0f}s），結束碼 {codes}')
    for t, i, _ in ps:
        note(open(f'/content/cnn6_{t}{i}.log').read()[-300:])
    if any(codes):
        raise SystemExit('有池失敗，看上面的紀錄')

# 3) kpers3：訓練 → 保留玩家 φ → 12 池（GPU）
if all(os.path.exists(f'{PM3}/{n}.npz') for n in NAMES):
    note('pm3 已有 12 池，跳過')
else:
    for mode in ('train', 'feats', 'pools'):
        if sh([sys.executable, '-u', f'{PROJ}/task1_embed/kpers3.py', PROJ, mode]):
            raise SystemExit(f'kpers3 {mode} 失敗；同一格再跑一次會續訓')

# 4) 和 v2026-11-19c 比
sh([sys.executable, '-u', f'{KE}/comb_r06.py', PROJ])
note(f'===== 全部完成 {time.strftime("%H:%M:%S")} =====')
