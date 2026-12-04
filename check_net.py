"""Sanity gate: random net -> engine 'evalfen' must match the numpy forward pass (feature indexing + quantisation)."""
import subprocess, sys, tempfile, os, numpy as np
from pxnet import *
exe = sys.argv[1] if len(sys.argv) > 1 else './px6'
rng = np.random.default_rng(1)
params = (rng.normal(0, .25, (768, H)).astype('f4'), rng.normal(0, .1, H).astype('f4'), rng.normal(0, .15, (NB, 2 * H)).astype('f4'), rng.normal(0, .1, NB).astype('f4'))
fn = os.path.join(tempfile.gettempdir(), 'check.nnue'); write_net(fn, *params); params = read_net(fn)
fens = ["rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1", "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 1",
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1", "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 b - - 0 1",
        "r1bq1rk1/pp2ppbp/2np1np1/8/3NP3/2N1BP2/PPPQ2PP/R3KB1R b KQ - 0 9"]
bad = 0
for fen in fens:
    b = np.full((1, 64), 12, np.uint8); r, f = 7, 0
    for ch in fen.split()[0]:
        if ch == '/': r -= 1; f = 0
        elif ch.isdigit(): f += int(ch)
        else: b[0, r * 8 + f] = 'pnbrqk'.index(ch.lower()) + (0 if ch.isupper() else 6); f += 1
    stm = 0 if fen.split()[1] == 'w' else 1
    ref = forward_np(params, b, [stm])[0]
    got = int(subprocess.check_output([exe, 'evalfen', fen, fn]).decode())
    ok = abs(ref - got) <= 3; bad += not ok
    print('OK ' if ok else 'BAD', fen[:40], round(float(ref), 1), got)
sys.exit(1 if bad else 0)
