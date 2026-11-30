"""Colab 一格跑完（11/23，L4 或 A100）：個人化落子模型（PM3）8 向 TTA 研究，見 pm3tta.py 的說明與事先定好的規則。
  0) 程式碼：沿用 /content/code_v23（predict_v23.py 裝的：共用 v2026-11-19b＋競賽一 v2026-11-23）；沒有就照 predict_v23 的方式裝
     訓練資料 /content/data/train 沒有就從 Drive 複製
  1) feats：保留玩家 17,282 盤每一手（GPU）→ /content/pm3tta（原方向＋8 向平均兩份）
  2) pools：12 池的 PM3t（8 向）與 PM3（原方向重算，檢查用）→ Drive task1_kpers/pm3tta/
  3) comb：決定一（w·PM3t 取代 8·PM3）、決定二（C／SET／DISC 權重）→ Drive task1_embed/pm3tta_decision.json
用法：!python /content/drive/MyDrive/比賽/AICUP2026_Go/task1_embed/run_pm3tta.py
紀錄：Drive task1_embed/pm3tta.log。中斷後同一格再跑：feats 做完（/content/pm3tta/row.npy 在）就跳過。
"""
import os
import subprocess
import sys
import time

B = '/content/drive/MyDrive/比賽'
PROJ = f'{B}/AICUP2026_Go'
D = f'{PROJ}/task1_embed'
CODE = '/content/code_v23'
LOG = f'{D}/pm3tta.log'
SCRIPT = f'{D}/pm3tta.py'
LOC = '/content/pm3tta'


def note(msg):
    print(msg, flush=True)
    with open(LOG, 'a', encoding='utf-8') as f:
        f.write(msg + '\n')


def sh(cmd, cwd=CODE):
    print('>>', ' '.join(cmd), flush=True)
    t0 = time.time()
    p = subprocess.Popen(cmd, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                         env=dict(os.environ, PYTHONPATH=CODE))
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


note(f'===== {time.strftime("%Y-%m-%d %H:%M:%S")} run_pm3tta =====')
if not os.path.exists(f'{CODE}/src/task1_version.py'):
    for d in (CODE, '/content/_p1', '/content/_p2'):
        subprocess.run(['rm', '-rf', d])
        os.makedirs(d)
    subprocess.run(['unzip', '-q', '-o', f'{PROJ}/舊版程式碼/AICUP2026_Go_code_v2026-11-19b.zip', '-d', '/content/_p1'], check=True)
    subprocess.run(f'cp -r /content/_p1/aicup2026_go/. {CODE}/', shell=True, check=True)
    subprocess.run(['unzip', '-q', '-o', f'{B}/AICUP2026_Go_task1_code_v2026-11-23.zip', '-d', '/content/_p2'], check=True)
    subprocess.run(f'cp -r /content/_p2/. {CODE}/', shell=True, check=True)
t1, sv = version(f'{CODE}/src/task1_version.py', 'TASK1_VERSION'), version(f'{CODE}/src/__init__.py', 'CODE_VERSION')
note(f'程式碼：競賽一 v{t1}｜共用 v{sv}（{CODE}）')
if (t1, sv) != ('2026-11-23', '2026-11-19b'):
    raise SystemExit('程式碼版本不對')
if not os.path.exists('/content/data/train/offsets.npy'):
    os.makedirs('/content/data/train', exist_ok=True)
    if sh(['cp', '-ru', f'{PROJ}/packed/train/.', '/content/data/train/'], cwd='/content'):
        raise SystemExit('複製訓練資料失敗')
sh(['nvidia-smi', '--query-gpu=name,memory.total', '--format=csv'], cwd='/content')
note(f'CPU {os.cpu_count()} 個')

if os.path.exists(f'{LOC}/row.npy'):
    note('feats 已有，跳過')
elif sh([sys.executable, '-u', SCRIPT, PROJ, 'feats']):
    raise SystemExit('feats 失敗')
if sh([sys.executable, '-u', SCRIPT, PROJ, 'pools']):
    raise SystemExit('pools 失敗')
if sh([sys.executable, '-u', SCRIPT, PROJ, 'comb'], cwd='/content'):
    raise SystemExit('comb 失敗')
note(f'===== 全部完成 {time.strftime("%H:%M:%S")} =====')
