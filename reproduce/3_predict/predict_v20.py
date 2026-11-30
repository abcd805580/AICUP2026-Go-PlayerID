"""Colab 一格跑完（11/20）：裝 v2026-11-20 的競賽一程式 → 新增測試集的 PM3（GPU）→ 產生 submission（和 v2026-11-20 notebook 第 14～21 格相同的指令）。
在 Colab 執行：  !python /content/drive/MyDrive/比賽/AICUP2026_Go/task1_embed/predict_v20.py
PM3 要 GPU（A100 約 3 分鐘；已算過就跳過）；需要 /content/data/train（沒有會自動從 Drive 複製）。完整紀錄寫到 Drive task1_embed/predict_v20.log。
submission 寫到 Drive predictions/，最後一行印出檔名；下載由 notebook 的下一格做。
"""
import glob
import os
import re
import shutil
import subprocess
import sys
from datetime import datetime

BASE = '/content/drive/MyDrive/比賽'
PROJ = f'{BASE}/AICUP2026_Go'
CODE = f'{PROJ}/code'
P = f'{PROJ}/packed'
CACHE = f'{PROJ}/checkpoints_task1/cache'
TESTS = f'{PROJ}/raw_official/tests'
NEED = '2026-11-20'
LOG = f'{PROJ}/task1_embed/predict_v20.log'
KEEP = re.compile('模式|等級|風格|向量|盤面|整組|判別|個人化|注意|submission|檢查|Error|Traceback|通過|不通過')
env = dict(os.environ, NUMBA_CACHE_DIR=f'{PROJ}/.numba_cache', PYTHONPATH=CODE)


def log(msg):
    print(msg, flush=True)
    with open(LOG, 'a', encoding='utf-8') as f:
        f.write(msg + '\n')


def run(args, keep=None):
    log('>> ' + ' '.join(args))
    p = subprocess.Popen(args, cwd=CODE, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    with open(LOG, 'a', encoding='utf-8') as f:
        for line in p.stdout:
            f.write(line)
            if keep is None or keep.search(line):
                print(line, end='', flush=True)
    return p.wait()


def _zip_key(p):   # 和 notebook 第 0 節相同
    m = re.search(r'_v(\d{4}-\d{2}-\d{2}[a-z]?)', os.path.basename(p))
    return (m.group(1) if m else '', os.path.getmtime(p))


def install(pattern, marker_name, inner, clean=()):
    """和 notebook 第 0 節的 install 相同：挑版本最新的 zip，換了才重裝。"""
    zips = sorted(glob.glob(f'{BASE}/{pattern}'), key=_zip_key)
    if not zips:
        raise SystemExit(f'「比賽」裡沒有 {pattern}')
    z = zips[-1]
    st = os.stat(z)
    sig = f'{st.st_size}-{int(st.st_mtime)}'
    marker = f'{CODE}/{marker_name}'
    if os.path.exists(marker) and open(marker).read() == sig:
        log(f'{os.path.basename(z)}：已是最新版，不用重裝')
        return
    shutil.rmtree('/content/_unzip', ignore_errors=True)
    os.makedirs('/content/_unzip')
    subprocess.run(['unzip', '-q', '-o', z, '-d', '/content/_unzip'], check=True)
    for g in clean:   # 只清掉競賽一自己的舊檔（和 notebook 相同）
        for f in glob.glob(g):
            os.remove(f)
    os.makedirs(CODE, exist_ok=True)
    subprocess.run(f'cp -r /content/_unzip/{inner}. "{CODE}/"', shell=True, check=True)
    open(marker, 'w').write(sig)
    log(f'{os.path.basename(z)}：已安裝')


def version(path, key):
    for line in open(path, encoding='utf-8'):
        if line.startswith(key):
            return line.split('=')[1].split('#')[0].strip().strip('\'"')
    return '0'


log(f'===== {datetime.now():%Y-%m-%d %H:%M:%S} predict_v20 =====')
install('AICUP2026_Go_code*.zip', '.installed_from_zip', 'aicup2026_go/')
install('AICUP2026_Go_task1_code*.zip', '.installed_task1_from_zip', '',
        clean=(f'{CODE}/src/task1_*.py', f'{CODE}/tests/test_task1.py'))
t1 = version(f'{CODE}/src/task1_version.py', 'TASK1_VERSION')
sv = version(f'{CODE}/src/__init__.py', 'CODE_VERSION')
if t1 != NEED:
    raise SystemExit(f'競賽一程式是 v{t1}，這支腳本要 v{NEED}')
if sv < '2026-11-12b':
    raise SystemExit(f'共用程式 v{sv} 太舊')
log(f'版本：競賽一程式 v{t1}｜共用程式 v{sv}')

if not os.path.exists('/content/data/train/meta.json'):
    os.makedirs('/content/data/train', exist_ok=True)
    subprocess.run(['cp', '-ru', f'{P}/train/.', '/content/data/train/'], check=True)
    log('訓練資料已複製到 /content/data/train')

# 第 14 格：找測試檔 → 打包（已有就跳過）→ firstmove
if run([sys.executable, '-m', 'src.task1_submit', 'locate', '--tests', TESTS]):
    raise SystemExit('找不到完整的官方測試資料')
run([sys.executable, '-m', 'src.task1_submit', 'prepare', '--tests', TESTS, '--work', P], keep=re.compile('已寫入|跳過|BOM|Error'))
if run([sys.executable, '-m', 'src.task1_submit', 'firstmove', '--train', '/content/data/train', '--work', P]):
    raise SystemExit('firstmove 失敗')

# 第 15～20 格的路徑（這些訊號都已經在 Drive 上算好；這裡只用，不重算）
LEVEL = f'{PROJ}/task1_level'
R09 = 'r09_policy_ch192_b10_k8_sym8_180k_ho80'
STYLE = f'{PROJ}/task1_style'
STYLE_REF = f'{PROJ}/meta/{R09}/feats_holdout__{R09}.npz'
EMB = f'{PROJ}/task1_embed/t2r02'
CNN = f'{PROJ}/task1_embed/cnnid_r05'          # v2026-11-19c
KP = f'{PROJ}/task1_kpers/kpers3_r01'          # v2026-11-20 起（選項特徵也看認人主幹）
# 第 19 格：新增測試集的 PM3（GPU；已算過、棋譜沒變就跳過）
R09_CKPT = f'{PROJ}/checkpoints/{R09}/last.pt'
KP_HEAD = f'{PROJ}/checkpoints_task1/kpers3_r01/last.pt'
KP_ID = f'{PROJ}/checkpoints_task1/cnnid_r05/last.pt'
import torch  # noqa: E402
if torch.cuda.is_available():
    if run([sys.executable, '-m', 'src.task1_kpers', 'tests', '--proj', PROJ, '--r09', R09_CKPT, '--data', '/content/data/train',
            '--games', f'{PROJ}/task1_embed/r09_holdout_games.npy', '--head', KP_HEAD, '--id-ckpt', KP_ID, '--out-dir', KP]):
        raise SystemExit('PM3 沒算完：看 Drive task1_embed/predict_v20.log')
else:
    log('沒有 GPU：沿用 Drive 上已算好的 PM3')
for need in (f'{CNN}/emb_query_private2.npy', f'{CNN}/emb_cand_private2.npy', f'{CNN}/emb_query_public2.npy',
             f'{CNN}/emb_cand_public2.npy', f'{CNN}/emb_r09ho.npy', f'{KP}/pm_private2.npy', f'{KP}/pm_public2.npy'):
    if not os.path.exists(need):
        raise SystemExit(f'缺 {need}')

# 第 21 格（MODE = ''）
MODE = ''
M = MODE.split()
LV = ['--level-dir', LEVEL] if os.path.exists(f'{LEVEL}/probs_query_private_opp.npy') else []
ST = ['--style-dir', STYLE, '--style-ref', STYLE_REF] if LV and os.path.exists(f'{STYLE}/feats_query_private2__{R09}.npz') and os.path.exists(STYLE_REF) else []
EM = ['--emb-dir', EMB] if LV and os.path.exists(f'{EMB}/emb_query_private2.npy') else []
CN = ['--cnnid-dir', CNN] if LV and os.path.exists(f'{CNN}/emb_query_private2.npy') else []
KPD = ['--kpers-dir', KP] if CN and '--no-disc' not in M and os.path.exists(f'{KP}/pm_private2.npy') else []
if not (LV and ST and EM and CN and KPD):
    raise SystemExit(f'有訊號沒找到：LV={bool(LV)} ST={bool(ST)} EM={bool(EM)} CN={bool(CN)} KPD={bool(KPD)}')
tag = 'fp_v3_t2_lvl_sty' \
    + ('_kata' if os.path.exists(f'{STYLE}/feats_query_private2__k02_kata_b18_ft_ho80.npz') else '') \
    + '_emb_cnn' \
    + ('_set_disc' if os.path.exists(f'{EMB}/emb_r09ho.npy') and os.path.exists(f'{CNN}/emb_r09ho.npy') else '') \
    + '_pm3'
OUT = f"{PROJ}/predictions/submission_player__{tag}__{datetime.now():%Y%m%d_%H%M}.csv"
run([sys.executable, '-m', 'src.task1_submit', 'predict', '--train', '/content/data/train', '--tests', TESTS, '--work', P,
     '--out', OUT, '--cache', CACHE] + M + LV + ST + EM + CN + KPD, keep=KEEP)
if not os.path.exists(OUT):
    raise SystemExit('submission 沒有產生：看 Drive task1_embed/predict_v20.log')
run([sys.executable, '-m', 'src.task1_submit', 'check', '--tests', TESTS, '--submission', OUT])
log(f'OUT = {OUT}')
