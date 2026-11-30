"""Colab 一格跑完重現核對（11/27，L4 約 3 小時、A100 約 1.5 小時）：
  0) 裝程式（共用 v2026-11-19b＋競賽一 v2026-11-23b = 最後一次預測用的版本）到 /content/code_repro，不動 Drive 上共用的 code/
  1) 訓練資料複製到 /content/data/train（verify_repro 要讀保留玩家的棋譜）
  2) 跑 verify_repro.py（每一段做完會跳過；中斷後同一格再跑會接著做）
用法：!python /content/drive/MyDrive/比賽/AICUP2026_Go/task1_reproduce/run_verify.py
紀錄：Drive task1_reproduce/check/verify.log；結果 compare.json、inputs_md5.json。
"""
import os
import shutil
import subprocess
import sys

B = '/content/drive/MyDrive/比賽'
PROJ = f'{B}/AICUP2026_Go'
CODE = '/content/code_repro'


def version(path, key):
    for line in open(path, encoding='utf-8'):
        if line.startswith(key):
            return line.split('=')[1].split('#')[0].strip().strip('\'"')
    return '0'


if not os.path.exists(f'{CODE}/.installed_v19b_v23b'):
    for d in (CODE, '/content/_r1', '/content/_r2'):
        shutil.rmtree(d, ignore_errors=True)
        os.makedirs(d)
    subprocess.run(['unzip', '-q', '-o', f'{PROJ}/舊版程式碼/AICUP2026_Go_code_v2026-11-19b.zip', '-d', '/content/_r1'], check=True)
    subprocess.run(f'cp -r /content/_r1/aicup2026_go/. {CODE}/', shell=True, check=True)
    z = f'{B}/AICUP2026_Go_task1_code_v2026-11-23b.zip'
    if not os.path.exists(z):
        z = f'{PROJ}/舊版程式碼/AICUP2026_Go_task1_code_v2026-11-23b.zip'
    subprocess.run(['unzip', '-q', '-o', z, '-d', '/content/_r2'], check=True)
    subprocess.run(f'cp -r /content/_r2/. {CODE}/', shell=True, check=True)
    open(f'{CODE}/.installed_v19b_v23b', 'w').write('ok')
t1, sv = version(f'{CODE}/src/task1_version.py', 'TASK1_VERSION'), version(f'{CODE}/src/__init__.py', 'CODE_VERSION')
print(f'程式碼：競賽一 v{t1}｜共用 v{sv}（{CODE}）', flush=True)
if (t1, sv) != ('2026-11-23b', '2026-11-19b'):
    raise SystemExit('程式碼版本不對')
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'numba'], check=False)
if not os.path.exists('/content/data/train/meta.json'):
    os.makedirs('/content/data/train', exist_ok=True)
    print('複製訓練資料到 /content/data/train …', flush=True)
    subprocess.run(['cp', '-ru', f'{PROJ}/packed/train/.', '/content/data/train/'], check=True)
subprocess.run(['nvidia-smi', '--query-gpu=name,memory.total', '--format=csv'])
env = dict(os.environ, REPRO_CODE=CODE)
code = subprocess.call([sys.executable, '-u', f'{PROJ}/task1_reproduce/verify_repro.py'], env=env)
print(f'verify_repro 結束碼 {code}', flush=True)
