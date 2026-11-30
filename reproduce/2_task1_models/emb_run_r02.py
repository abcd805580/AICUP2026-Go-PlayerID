"""競賽一（11/12）：同一人判定模型第二版 emb_t2_r02。設定和 r01 完全一樣（黑白都用、24,000 步），
只把「不進訓練的玩家」換成競賽二 r09 的 794 位保留玩家，這樣同一批玩家上 fp、風格（r09）、向量三種訊號都沒偏差，
才能一起挑合併的權重。在 Colab（A100，約 55 分鐘）跑，需要 /content/data/train：

    !python /content/drive/MyDrive/比賽/AICUP2026_Go/task1_embed/emb_run_r02.py

每 2,000 步存檔，中斷後再跑會續訓；練完算向量：r09 保留玩家的 17,282 盤（本機驗證用）＋ 新增測試集 4 個打包目錄。
"""
import os, subprocess, sys
PROJ = '/content/drive/MyDrive/比賽/AICUP2026_Go'
CODE, D = f'{PROJ}/code', f'{PROJ}/task1_embed'
OUT = f'{D}/t2r02'
CK = f'{PROJ}/checkpoints_task1/emb_t2_r02'
env = dict(os.environ, PYTHONPATH=CODE)
os.makedirs(OUT, exist_ok=True)

def run(args):
    print('>>', ' '.join(args), flush=True)
    if subprocess.run([sys.executable, '-m', 'src.task1_embed'] + args, cwd=CODE, env=env).returncode:
        raise SystemExit('上面那一步失敗了')

run(['train', '--data', '/content/data/train', '--out', CK, '--exclude-players', f'{D}/r09_holdout_players.npy',
     '--colors', 'both', '--steps', '24000', '--max-hours', '1.5', '--log-every', '500'])
run(['embed', '--ckpt', f'{CK}/last.pt', '--data', '/content/data/train', '--games', f'{D}/r09_holdout_games.npy',
     '--out', f'{OUT}/emb_r09ho.npy'])
for split in ('public2', 'private2'):
    for kind in ('cand', 'query'):
        run(['embed', '--ckpt', f'{CK}/last.pt', '--data', f'{PROJ}/packed/task1_{kind}_{split}',
             '--out', f'{OUT}/emb_{kind}_{split}.npy'])
print('全部完成 ->', OUT)
