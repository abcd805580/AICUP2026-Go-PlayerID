"""重現核對（11/23，Colab GPU）：用已訓練好的權重，把最終版 v2026-11-23b 用到的測試集訊號重算到「新的資料夾」，
再產生一份 submission，和最後一次上傳的那一份比（md5、每題前 5 名）。Drive 上原本的檔案一個都不覆蓋。

重算的（和最終版有關的全部）：
  * 指紋 F（fp_v3／fp_t2；CPU）——用新的快取資料夾，所以會真的重算
  * 風格 r09 每盤特徵（task1_style infer；GPU）
  * 同一人判定向量 emb_t2_r02（task1_embed embed-tests ＋ 保留玩家 17,282 盤）
  * 盤面認人向量 cnnid_r05，推論 8 向對稱平均（task1_cnnid embed-tests --tta 8 ＋ 保留玩家 17,282 盤）
  * 個人化落子 PM3t（task1_kpers tests --tta 8：kpers3_r01 ＋ cnnid_r05 主幹，8 向平均）
  * 整組比對 SET（predict 時在 CPU 上用保留玩家重練 10 個種子）與判別 DISC（predict 時算）
沒重算、直接複製的（理由寫在後面）：
  * 等級機率 task1_level（r06）：最終版的融合沒有用到（有風格訊號時就不加等級訊號），只是 predict 的開關條件
  * KataGo k02 的測試集特徵（L4 約 7 小時、A100 約 2 小時）：改成用 infer-kata 內建的核對——
    抽 200 盤保留玩家重算，和競賽二算好的參考檔比（相對差中位數要 < 1e-2）

用法（/content/data/train 要準備好；程式碼資料夾用環境變數 REPRO_CODE 指定，裝的是最後一次預測用的
共用程式 v2026-11-19b＋競賽一程式 v2026-11-23b；不給就用 Drive 上的 code/）：
    import os; os.environ['REPRO_CODE'] = '/content/code_repro'
    !python /content/drive/MyDrive/比賽/AICUP2026_Go/task1_reproduce/verify_repro.py
每一段做完會跳過（中斷後同一行再跑會接著做）。紀錄寫到 Drive task1_reproduce/check/verify.log，
結果寫到同資料夾的 compare.json 與 inputs_md5.json。
"""
import glob
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

PROJ = '/content/drive/MyDrive/比賽/AICUP2026_Go'
CODE = os.environ.get('REPRO_CODE', f'{PROJ}/code')   # 裝好兩個 zip 的程式碼資料夾（核對時用本機的，不動 Drive 上共用的 code/）
TESTS = f'{PROJ}/raw_official/tests'
P = f'{PROJ}/packed'
TRAIN = '/content/data/train'
OUT = Path(os.environ.get('REPRO_OUT', f'{PROJ}/task1_reproduce/check'))
LOG = OUT / 'verify.log'
NEED = '2026-11-23b'
ORIG_SUB = f'{PROJ}/predictions/submission_player__fp_v3_t2_lvl_sty_kata_emb_cnntta_set_disc_pm3tta__20261123_0831.csv'
ORIG_MD5 = 'eae2160b7d9e68c0cc209862672926ff'        # 11/23 17:09 上傳 AIdea 的那一份（最後一次）
R06 = 'r06_policy_ch192_b10_k8_sym8_180k'
R09 = 'r09_policy_ch192_b10_k8_sym8_180k_ho80'
KATA = 'k02_kata_b18_ft_ho80'
CK_R09 = f'{PROJ}/checkpoints/{R09}/last.pt'
CK_EMB = f'{PROJ}/checkpoints_task1/emb_t2_r02/last.pt'
CK_CNN = f'{PROJ}/checkpoints_task1/cnnid_r05/last.pt'
CK_KP = f'{PROJ}/checkpoints_task1/kpers3_r01/last.pt'
HOLD_G = f'{PROJ}/task1_embed/r09_holdout_games.npy'
STYLE_REF = f'{PROJ}/meta/{R09}/feats_holdout__{R09}.npz'
ORIG = {'level': f'{PROJ}/task1_level', 'style': f'{PROJ}/task1_style', 'emb': f'{PROJ}/task1_embed/t2r02',
        'cnn': f'{PROJ}/task1_embed/cnnid_r05_tta', 'kp': f'{PROJ}/task1_kpers/kpers3_r01_tta'}
NEW = {'level': OUT / 'task1_level', 'style': OUT / 'task1_style', 'emb': OUT / 't2r02',
       'cnn': OUT / 'cnnid_r05_tta', 'kp': OUT / 'kpers3_r01_tta'}
env = dict(os.environ, PYTHONPATH=CODE, NUMBA_CACHE_DIR=f'{PROJ}/.numba_cache',
           KATAGO_PY=os.environ.get('KATAGO_PY', '/content/KataGo/python'))


def log(msg):
    print(msg, flush=True)
    with open(LOG, 'a', encoding='utf-8') as f:
        f.write(msg + '\n')


def run(args, what):
    """跑一個子程序；紀錄在子程序結束後一次寫進 Drive（FUSE 要關檔才會同步）。"""
    log('>> ' + ' '.join(str(x) for x in args))
    t0 = time.time()
    p = subprocess.Popen([str(x) for x in args], cwd=CODE, env=env, stdout=subprocess.PIPE,
                         stderr=subprocess.STDOUT, text=True)
    lines = []
    for line in p.stdout:
        print(line, end='', flush=True)
        lines.append(line)
    code = p.wait()
    with open(LOG, 'a', encoding='utf-8') as f:
        f.writelines(lines)
    log(f'   {what}：結束碼 {code}，{time.time() - t0:.0f}s')
    if code:
        raise SystemExit(f'{what} 失敗（看 {LOG}）')


def md5(path, chunk=1 << 22):
    h = hashlib.md5()
    with open(path, 'rb') as f:
        while b := f.read(chunk):
            h.update(b)
    return h.hexdigest()


def version(path, key):
    for line in open(path, encoding='utf-8'):
        if line.startswith(key):
            return line.split('=')[1].split('#')[0].strip().strip('\'"')
    return '0'


OUT.mkdir(parents=True, exist_ok=True)
log(f'===== {time.strftime("%Y-%m-%d %H:%M:%S")} verify_repro =====')
t1 = version(f'{CODE}/src/task1_version.py', 'TASK1_VERSION')
sv = version(f'{CODE}/src/__init__.py', 'CODE_VERSION')
log(f'程式碼：競賽一 v{t1}｜共用 v{sv}')
if t1 != NEED:
    raise SystemExit(f'競賽一程式是 v{t1}，這支核對要 v{NEED}（先跑 notebook 第 0 節安裝 v{NEED} 的 zip）')
if not os.path.exists(f'{TRAIN}/meta.json'):
    raise SystemExit(f'{TRAIN} 還沒準備好：先跑 notebook 第 2 節「複製到本機」那格')
import torch  # noqa: E402
gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else '沒有 GPU'
log(f'GPU：{gpu}｜Python {sys.version.split()[0]}｜torch {torch.__version__}（CUDA {torch.version.cuda}）｜numpy {np.__version__}')
if not torch.cuda.is_available():
    raise SystemExit('這支核對要 GPU（風格、向量、個人化落子都在 GPU 上算）')

# 0) 輸入檔的 md5（權重、參考檔、測試題）——報告與重現包用
mf_in = OUT / 'inputs_md5.json'
if not mf_in.exists():
    t0 = time.time()
    files = [CK_R09, f'{PROJ}/checkpoints/{R06}/last.pt', f'{PROJ}/checkpoints/{KATA}/last.pt', CK_EMB, CK_CNN, CK_KP,
             f'{PROJ}/katago/b18c384nbt-humanv0.ckpt', STYLE_REF, HOLD_G, f'{PROJ}/task1_embed/r09_holdout_players.npy',
             f'{PROJ}/packed/train/moves.npy', ORIG_SUB]
    files += sorted(glob.glob(f'{PROJ}/meta/*/feats_holdout__{KATA}.npz'))[:1]
    files += sorted(glob.glob(f'{TESTS}/*.csv'))
    got = {}
    for f in files:
        got[f.replace(PROJ + '/', '')] = {'md5': md5(f), 'bytes': os.path.getsize(f)} if os.path.exists(f) else '找不到'
    mf_in.write_text(json.dumps(got, ensure_ascii=False, indent=1), encoding='utf-8')
    log(f'輸入檔 md5 → {mf_in.name}（{len(got)} 個，{time.time() - t0:.0f}s）')
o = json.loads(mf_in.read_text(encoding='utf-8')).get(ORIG_SUB.replace(PROJ + '/', ''), {})
log(f'上傳的那一份：md5 {o.get("md5") if isinstance(o, dict) else o}（預期 {ORIG_MD5}）')

# 1) 打包測試題（已打包就跳過）、firstmove
run([sys.executable, '-m', 'src.task1_submit', 'locate', '--tests', TESTS], '找測試檔')
run([sys.executable, '-m', 'src.task1_submit', 'prepare', '--tests', TESTS, '--work', P], '打包測試題')

# 2) 直接複製：等級機率（最終版沒用到）、KataGo 測試集特徵（太久，改用 200 盤核對）
if not NEW['level'].exists():
    shutil.copytree(ORIG['level'], NEW['level'])
    log('等級機率：複製原本的（最終版融合沒用到，只是 predict 的開關條件）')
NEW['style'].mkdir(parents=True, exist_ok=True)
kfiles = glob.glob(f"{ORIG['style']}/*{KATA}*") + glob.glob(f"{ORIG['style']}/manifest_kata.json")
if not any('query_private2' in f for f in kfiles):
    raise SystemExit(f"{ORIG['style']} 裡找不到 KataGo 的測試集特徵")
for f in kfiles:
    dst = NEW['style'] / Path(f).name
    if not dst.exists():
        shutil.copy(f, dst)
log('KataGo 測試集特徵：複製原本的；下一步只抽 200 盤保留玩家重算核對')

# 3) 風格（r09）全部重算；KataGo 抽 200 盤核對（其餘已存在會跳過）
run([sys.executable, '-m', 'src.task1_style', 'infer', '--proj', PROJ, '--style-dir', NEW['style']], '風格特徵 r09')
run([sys.executable, '-m', 'src.task1_style', 'infer-kata', '--proj', PROJ, '--style-dir', NEW['style'],
     '--check-games', '200'], 'KataGo k02 核對')

# 4) 同一人判定向量 emb_t2_r02：4 份測試集 ＋ 保留玩家
run([sys.executable, '-m', 'src.task1_embed', 'embed-tests', '--proj', PROJ, '--ckpt', CK_EMB, '--out-dir', NEW['emb']],
    '向量 emb_t2_r02（測試集）')
if not (NEW['emb'] / 'emb_r09ho.npy').exists():
    run([sys.executable, '-m', 'src.task1_embed', 'embed', '--ckpt', CK_EMB, '--data', TRAIN, '--games', HOLD_G,
         '--out', NEW['emb'] / 'emb_r09ho.npy'], '向量 emb_t2_r02（保留玩家）')

# 5) 盤面認人向量 cnnid_r05（8 向平均）：新增測試集 ＋ 保留玩家
wk = str(min(12, os.cpu_count() or 8))
run([sys.executable, '-m', 'src.task1_cnnid', 'embed-tests', '--proj', PROJ, '--ckpt', CK_CNN, '--out-dir', NEW['cnn'],
     '--workers', wk, '--tta', '8'], '盤面認人 cnnid_r05 8 向（測試集）')
if not (NEW['cnn'] / 'emb_r09ho.npy').exists():
    run([sys.executable, '-m', 'src.task1_cnnid', 'embed', '--ckpt', CK_CNN, '--data', TRAIN, '--games', HOLD_G,
         '--out', NEW['cnn'] / 'emb_r09ho.npy', '--workers', wk, '--tta', '8'], '盤面認人 cnnid_r05 8 向（保留玩家）')
shutil.copy(HOLD_G, OUT / 'r09_holdout_games.npy')   # task1_set 從 <emb-dir>/../ 讀保留玩家的盤號

# 6) 個人化落子 PM3t（8 向平均）
run([sys.executable, '-m', 'src.task1_kpers', 'tests', '--proj', PROJ, '--r09', CK_R09, '--data', TRAIN,
     '--games', HOLD_G, '--head', CK_KP, '--id-ckpt', CK_CNN, '--out-dir', NEW['kp'], '--tta', '8', '--workers', wk],
    '個人化落子 PM3t 8 向')

# 7) 產生 submission（新的快取資料夾：指紋與整組模型都重算）
SUB = OUT / 'submission_repro.csv'
if not SUB.exists():
    run([sys.executable, '-m', 'src.task1_submit', 'firstmove', '--train', TRAIN, '--work', P], 'firstmove')
    run([sys.executable, '-m', 'src.task1_submit', 'predict', '--train', TRAIN, '--tests', TESTS, '--work', P,
         '--out', SUB, '--cache', OUT / 'cache', '--level-dir', NEW['level'], '--style-dir', NEW['style'],
         '--style-ref', STYLE_REF, '--emb-dir', NEW['emb'], '--cnnid-dir', NEW['cnn'], '--kpers-dir', NEW['kp']], 'predict')
run([sys.executable, '-m', 'src.task1_submit', 'check', '--tests', TESTS, '--submission', SUB], '提交前檢查')


# 8) 比較：submission 與每個訊號檔
def read_sub(path):
    import csv
    with open(path, encoding='utf-8-sig', newline='') as f:
        rows = list(csv.reader(f))
    return rows[0], {r[0]: r[1:] for r in rows[1:]}


res = {'orig_md5': md5(ORIG_SUB), 'new_md5': md5(SUB)}
res['identical_file'] = res['orig_md5'] == res['new_md5']
h0, A = read_sub(ORIG_SUB)
h1, B = read_sub(SUB)
res['same_header'] = h0 == h1
res['same_questions'] = sorted(A) == sorted(B)
per = {}
for q in A:
    pre = q.split('_')[0]
    d = per.setdefault(pre, {'n': 0, 'same_row': 0, 'same_top1': 0, 'same_top5_set': 0})
    a, b = A[q], B.get(q, [])
    d['n'] += 1
    d['same_row'] += a == b
    d['same_top1'] += bool(a) and bool(b) and a[0] == b[0]
    d['same_top5_set'] += set(a) == set(b)
res['per_prefix'] = per


def cmp_arrays(x, y):
    x, y = np.asarray(x, np.float64), np.asarray(y, np.float64)
    if x.shape != y.shape:
        return {'shape': [list(x.shape), list(y.shape)]}
    out = {'shape': list(x.shape), 'max_abs_diff': float(np.abs(x - y).max()) if x.size else 0.0,
           'max_abs': float(np.abs(x).max()) if x.size else 0.0}
    if x.ndim == 2 and x.shape[1] >= 64:   # 每盤向量：逐列餘弦
        cx = (x * y).sum(1) / (np.linalg.norm(x, axis=1) * np.linalg.norm(y, axis=1) + 1e-12)
        out['min_row_cos'] = float(cx.min())
    return out


sig = {}
for key in ('style', 'emb', 'cnn', 'kp'):
    for f in sorted(glob.glob(f'{NEW[key]}/*.np[yz]')):
        g = Path(ORIG[key]) / Path(f).name
        if not g.exists():
            continue
        if f.endswith('.npy'):
            sig[f'{key}/{Path(f).name}'] = cmp_arrays(np.load(f), np.load(g))
        else:
            za, zb = np.load(f), np.load(g)
            for k in za.files:
                if k in zb.files and np.issubdtype(za[k].dtype, np.number):
                    sig[f'{key}/{Path(f).name}:{k}'] = cmp_arrays(za[k], zb[k])
res['signals'] = sig
(OUT / 'compare.json').write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding='utf-8')
log(f"submission：原本 {res['orig_md5']}｜重算 {res['new_md5']}｜{'逐位元組相同' if res['identical_file'] else '不同'}")
for pre, d in per.items():
    log(f"  {pre}：{d['n']} 題，整列相同 {d['same_row']}、第一名相同 {d['same_top1']}、前 5 名集合相同 {d['same_top5_set']}")
worst = sorted(((v.get('max_abs_diff', -1) / (v.get('max_abs', 1) or 1), k) for k, v in sig.items() if 'max_abs_diff' in v))[-5:]
log('訊號檔相對差最大的 5 個：' + '；'.join(f'{k} {r:.1e}' for r, k in worst))
log(f'===== 完成 {time.strftime("%H:%M:%S")} → {OUT}/compare.json =====')
