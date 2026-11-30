"""官方 Python（v1.15.3）算 KataGo 特徵，當作對照答案。"""
import sys, numpy as np
sys.path.insert(0, 'K115/python')
from board import Board
from features import Features
from gamestate import GameState
import modelconfigs
STRIDE = 362
CFG = modelconfigs.config_of_name['b18c384nbt']
FEAT = Features(CFG, 19)
def ref_game(m, komi):
    """回傳 (T, 22+19, 361) uint8/float：每一手之前的局面、輪到下那一手的人。"""
    rules = dict(GameState.RULES_JAPANESE); rules['whiteKomi'] = komi
    gs = GameState(19, rules)
    T = len(m); out = np.zeros((T, 41, 361), np.float32)
    for t, v in enumerate(m):
        idx, col = int(v) % STRIDE, int(v) // STRIDE + 1
        pla = Board.BLACK if col == 1 else Board.WHITE
        gs.board.pla = pla
        b, g = gs.get_input_features(FEAT)
        out[t, :22] = b[0].reshape(22, 361)
        out[t, 22:] = g[0][:, None]
        loc = Board.PASS_LOC if idx == 361 else gs.board.loc(idx % 19, idx // 19)
        try:
            gs.play(pla, loc)
        except Exception as e:
            return out[:t + 1], t, str(e)
    return out, T, None
