"""產生 tests/data/kata_ref.npz：KataGo 官方 Python（v1.15.3）對幾盤「故意打得很亂」的假棋算出來的輸入特徵。"""
import sys, numpy as np
sys.path.insert(0, '.')
sys.path.insert(0, './tests')
from test_kata import fighting_game, FIXTURE_GAMES
from ref_feats import ref_game
bins, glob, lens, komis = [], [], [], []
for seed, n_moves, komi in FIXTURE_GAMES:
    m = fighting_game(seed, n_moves)
    ref, T, err = ref_game(m, komi)
    assert err is None and T == len(m), (seed, err)
    b = ref[:, :22] > 0.5
    assert np.array_equal(ref[:, :22], b.astype(np.float32))
    bins.append(np.packbits(b.reshape(T, -1), axis=1)); glob.append(ref[:, 22:, 0].copy()); lens.append(T); komis.append(komi)
    print(f'seed {seed}: {T} 手；打劫禁著點 {int(b[:, 6].any(1).sum())} 個局面、征子(14) {int(b[:, 14].any(1).sum())}、征子下法(17) {int(b[:, 17].any(1).sum())}、pass 紀錄 {int((ref[:, 22:27, 0] > 0).any(1).sum())}')
np.savez_compressed('./tests/data/kata_ref.npz', bins=np.concatenate(bins), glob=np.concatenate(glob).astype(np.float32),
                    lens=np.array(lens), source=np.array('KataGo v1.15.3 python/features.py (cd0ed6c0), RULES_JAPANESE'))
import os; print(os.path.getsize('./tests/data/kata_ref.npz'), 'bytes')
