"""Colab 一格跑完（11/19 晚上，A100）：cnnid_r05 訓練＋向量 → 12 池評估（C2、判別、整組都換成 r05）→ 和 v2026-11-19b 比。
在程式碼資料夾執行：  import os; os.chdir(CODE)  然後  !python {PROJ}/task1_embed/cnn5_all.py
紀錄同時寫到 Drive task1_embed/cnnid_r05/all.log。
"""
import os
import subprocess
import sys
import time

PROJ = '/content/drive/MyDrive/比賽/AICUP2026_Go'
KE = f'{PROJ}/task1_embset'
S = f'{KE}/embset_eval_colab_v3.py'
NEW = f'{PROJ}/task1_embed/cnnid_r05/emb_r09ho.npy'
OUT = f'{KE}/eval_cnn5'
LOG = f'{PROJ}/task1_embed/cnnid_r05/all.log'
os.makedirs(f'{PROJ}/task1_embed/cnnid_r05', exist_ok=True)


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


sh(['nvidia-smi', '--query-gpu=name,memory.total', '--format=csv'])
t0 = time.time()
os.makedirs('/content/data/train', exist_ok=True)
if sh(['cp', '-ru', f'{PROJ}/packed/train/.', '/content/data/train/']):
    raise SystemExit('複製訓練資料失敗')
print(f'訓練資料已複製（{time.time() - t0:.0f}s）', flush=True)
if sh([sys.executable, '-u', f'{PROJ}/task1_embed/cnnid_run_r05.py']):
    raise SystemExit('cnnid_r05 沒有跑完；同一格再跑一次會續訓')
if not os.path.exists(NEW):
    raise SystemExit(f'找不到 {NEW}')
env = dict(os.environ, CNN_NEW=NEW, EVAL_OUT=OUT, SETK_LOCAL='/content/cnn5_in.npz')
if sh([sys.executable, '-u', S, PROJ, 'prep'], env=env):
    raise SystemExit('prep 失敗')
t0 = time.time()
ps = [(t, i, subprocess.Popen([sys.executable, '-u', S, PROJ, 'pool', t, str(i)], env=env,
                              stdout=open(f'/content/cnn5_{t}{i}.log', 'w'), stderr=subprocess.STDOUT))
      for t in ('orig', 'n91', 'n92') for i in range(4)]
codes = [p.wait() for _, _, p in ps]
print(f'12 池完成（{time.time() - t0:.0f}s），結束碼 {codes}', flush=True)
for t, i, _ in ps:
    txt = open(f'/content/cnn5_{t}{i}.log').read()[-400:]
    print(txt, flush=True)
    with open(LOG, 'a', encoding='utf-8') as f:
        f.write(txt + '\n')
if any(codes):
    raise SystemExit('有池失敗，看上面的紀錄')
sh([sys.executable, '-u', f'{KE}/comb_r05.py', PROJ])
