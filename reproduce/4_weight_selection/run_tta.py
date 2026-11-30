"""Colab 一格跑完（11/23，L4 或 A100）：
  0) 裝程式（共用 v2026-11-19b＋競賽一 v2026-11-20 = 最後一次預測用的版本，裝在 /content/code_repro，不動 Drive 上共用的 code/）、複製訓練資料
  1) 報告用消融表（task1_reproduce/ablation_v20.py，CPU 幾秒）
  2) cnnid_r05 推論 8 向 TTA：保留玩家 17,282 盤（GPU）
  3) 12 池評估：A（TTA）、B（整組 10 個種子）、AB（兩者）（CPU，12 池平行）
  4) comb_tta.py 依事先定好的規則判斷；採用 A 或 AB 才算新增測試集 4 包的 TTA 向量（GPU）
用法：!python /content/drive/MyDrive/比賽/AICUP2026_Go/task1_embed/run_tta.py
紀錄：Drive task1_embed/tta.log（每一步結束時寫入）。中斷後同一格再跑，做完的會跳過。
"""
import json
import os
import shutil
import subprocess
import sys
import time

B = '/content/drive/MyDrive/比賽'
PROJ = f'{B}/AICUP2026_Go'
KE = f'{PROJ}/task1_embset'
D = f'{PROJ}/task1_embed'
CODE = '/content/code_repro'
LOG = f'{D}/tta.log'
EV = f'{KE}/embset_eval_colab_v3.py'
TTA = f'{D}/cnnid_r05_tta/emb_r09ho.npy'
NAMES = [f'{t}{i}' for t in ('orig', 'n91', 'n92') for i in range(4)]


def note(msg):
    print(msg, flush=True)
    with open(LOG, 'a', encoding='utf-8') as f:
        f.write(msg + '\n')


def sh(cmd, env=None, cwd=CODE):
    """子程序的輸出即時印出，結束後一次寫進 Drive 紀錄（FUSE 要關檔才會同步）。"""
    print('>>', ' '.join(cmd), flush=True)
    t0 = time.time()
    p = subprocess.Popen(cmd, env=env, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    lines = []
    for line in p.stdout:
        print(line, end='', flush=True)
        lines.append(line)
    code = p.wait()
    with open(LOG, 'a', encoding='utf-8') as f:
        f.write('>> ' + ' '.join(cmd) + '\n')
        f.writelines(lines)
        f.write(f'   （結束碼 {code}，{time.time() - t0:.0f}s）\n')
    return code


def version(path, key):
    for line in open(path, encoding='utf-8'):
        if line.startswith(key):
            return line.split('=')[1].split('#')[0].strip().strip('\'"')
    return '0'


note(f'===== {time.strftime("%Y-%m-%d %H:%M:%S")} run_tta =====')
# 0) 程式碼與資料
marker = f'{CODE}/.installed_v19b_v20'
if not os.path.exists(marker):
    for d in (CODE, '/content/_u1', '/content/_u2'):
        shutil.rmtree(d, ignore_errors=True)
        os.makedirs(d)
    subprocess.run(['unzip', '-q', '-o', f'{PROJ}/舊版程式碼/AICUP2026_Go_code_v2026-11-19b.zip', '-d', '/content/_u1'], check=True)
    subprocess.run(f'cp -r /content/_u1/aicup2026_go/. {CODE}/', shell=True, check=True)
    subprocess.run(['unzip', '-q', '-o', f'{B}/AICUP2026_Go_task1_code_v2026-11-20.zip', '-d', '/content/_u2'], check=True)
    subprocess.run(f'cp -r /content/_u2/. {CODE}/', shell=True, check=True)
    open(marker, 'w').write('ok')
t1, sv = version(f'{CODE}/src/task1_version.py', 'TASK1_VERSION'), version(f'{CODE}/src/__init__.py', 'CODE_VERSION')
note(f'程式碼：競賽一 v{t1}｜共用 v{sv}（{CODE}）')
if (t1, sv) != ('2026-11-20', '2026-11-19b'):
    raise SystemExit('程式碼版本不對')
sh([sys.executable, '-m', 'pip', 'install', '-q', 'numba'], cwd='/content')
os.makedirs('/content/data/train', exist_ok=True)
if sh(['cp', '-ru', f'{PROJ}/packed/train/.', '/content/data/train/'], cwd='/content'):
    raise SystemExit('複製訓練資料失敗')
sh(['nvidia-smi', '--query-gpu=name,memory.total', '--format=csv'], cwd='/content')
note(f'CPU {os.cpu_count()} 個')

# 1) 報告用消融表
if os.path.exists(f'{PROJ}/task1_reproduce/ablation_v20.json'):
    note('消融表已有，跳過')
elif sh([sys.executable, '-u', f'{PROJ}/task1_reproduce/ablation_v20.py', PROJ], cwd='/content'):
    note('注意：消融表失敗（不影響後面）')

# 2) 保留玩家的 TTA 向量
if sh([sys.executable, '-u', f'{D}/tta_r05.py', PROJ, 'holdout']):
    raise SystemExit('TTA（保留玩家）失敗')

# 3) 12 池評估
for v, out, extra in (('A', 'eval_cnn5tta', {'CNN_NEW': TTA}),
                      ('B', 'eval_cnn5s10', {'CNN_NEW': f'{D}/cnnid_r05/emb_r09ho.npy', 'SETK_SEEDS': '10'}),
                      ('AB', 'eval_cnn5tta_s10', {'CNN_NEW': TTA, 'SETK_SEEDS': '10'})):
    if all(os.path.exists(f'{KE}/{out}/{n}.npz') for n in NAMES):
        note(f'{v}（{out}）已有 12 池，跳過')
        continue
    env = dict(os.environ, EVAL_OUT=f'{KE}/{out}', SETK_LOCAL=f'/content/{out}_in.npz', **extra)
    if sh([sys.executable, '-u', EV, PROJ, 'prep'], env=env):
        raise SystemExit(f'{v} prep 失敗')
    t0 = time.time()
    ps = [(t, i, subprocess.Popen([sys.executable, '-u', EV, PROJ, 'pool', t, str(i)], env=env, cwd=CODE,
                                  stdout=open(f'/content/{out}_{t}{i}.log', 'w'), stderr=subprocess.STDOUT))
          for t in ('orig', 'n91', 'n92') for i in range(4)]
    codes = [p.wait() for _, _, p in ps]
    note(f'{v}：12 池完成（{time.time() - t0:.0f}s），結束碼 {codes}')
    for t, i, _ in ps:
        note(open(f'/content/{out}_{t}{i}.log').read()[-300:])
    if any(codes):
        raise SystemExit(f'{v} 有池失敗，看上面的紀錄')

# 4) 判斷；採用才算測試集
sh([sys.executable, '-u', f'{D}/comb_tta.py', PROJ], cwd='/content')
dec = json.load(open(f'{D}/tta_decision.json', encoding='utf-8'))
if dec.get('adopt') in ('A', 'AB'):
    note(f'採用 {dec["adopt"]}：算新增測試集的 TTA 向量')
    if sh([sys.executable, '-u', f'{D}/tta_r05.py', PROJ, 'tests']):
        raise SystemExit('TTA（測試集）失敗')
elif dec.get('adopt') == 'B':
    note('採用 B（只改整組種子數）：不用算新的向量')
else:
    note('都不採用：v2026-11-20 維持')
note(f'===== 全部完成 {time.strftime("%H:%M:%S")} =====')
