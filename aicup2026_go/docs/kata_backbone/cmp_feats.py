import sys, time, numpy as np
sys.path.insert(0, '.')
from src.kata_board import replay_and_sample_kata
from ref_feats import ref_game
P = '../po/test_public/'
mv = np.load(P + 'moves.npy'); off = np.load(P + 'offsets.npy')
games = [int(a) for a in sys.argv[1:]] or list(range(8))
tot = bad = 0; tn = tr = 0.0; perplane = np.zeros(41, int)
for g in games:
    m = mv[off[g]:off[g + 1]]
    a = time.time(); ref, T, err = ref_game(m, 6.5); tr += time.time() - a
    a = time.time(); mine = replay_and_sample_kata(m, np.arange(len(m)), 6.5, with_ours=False).reshape(len(m), 41, 361); tn += time.time() - a
    n = ref.shape[0]
    d = np.abs(mine[:n] - ref) > 1e-6
    tot += n; nb = int(d.any((1, 2)).sum()); bad += nb; perplane += d.any(2).sum(0)
    if nb or err:
        t = int(np.nonzero(d.any((1, 2)))[0][0]) if nb else -1
        print(f'game {g}: {n} 局面、不一致 {nb}（第一個在第 {t} 手，平面 {np.nonzero(d[t].any(1))[0].tolist() if nb else []}）err={err}')
print(f'{len(games)} 盤 {tot} 個局面：不一致 {bad}；各平面不一致次數 {perplane.tolist()}')
print(f'官方 Python {1000 * tr / tot:.2f} ms/局面；numba {1000 * tn / tot:.3f} ms/局面（含第一次編譯）')
