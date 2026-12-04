"""Shared net format + feature code for PX 6 (numpy only)."""
import struct, numpy as np
H, NB = 128, 8
REC = np.dtype([('b', 'u1', 64), ('stm', 'u1'), ('res', 'u1'), ('score', '<i2')])

def feat_idx(b):
    """b: (N,64) uint8 piece codes (0..11, 12 empty; sq a1=0). Returns (N,2,64) int64 feature index per perspective, 768 = none."""
    b = b.astype(np.int64); sq = np.arange(64)[None, :]
    occ = b < 12; col = b // 6; pt = b % 6
    out = np.full((b.shape[0], 2, 64), 768, dtype=np.int64)
    for g in range(2):
        idx = (col != g) * 384 + pt * 64 + (sq ^ 56 if g else sq)
        out[:, g] = np.where(occ, idx, 768)
    return out

def bucket(b):
    pc = (np.asarray(b) < 12).sum(axis=1)
    return np.clip((pc - 2) // 4, 0, NB - 1)

def write_net(fn, ftw, ftb, ow, ob):
    """float params: ftw (768,H) ftb (H) ow (NB,2H) ob (NB)"""
    q = lambda x, s: np.clip(np.round(x * s), -32767, 32767).astype('<i2')
    with open(fn, 'wb') as f:
        f.write(b'PX6N' + struct.pack('<iii', 1, H, NB))
        f.write(q(ftw, 255).tobytes()); f.write(q(ftb, 255).tobytes()); f.write(q(ow, 64).tobytes())
        f.write(np.round(ob * 255 * 64).astype('<i4').tobytes())

def read_net(fn):
    d = open(fn, 'rb').read(); assert d[:4] == b'PX6N'
    v, h, nb = struct.unpack('<iii', d[4:16]); assert (v, h, nb) == (1, H, NB)
    o = 16
    def take(n, dt):
        nonlocal o; a = np.frombuffer(d, dtype=dt, count=n, offset=o); o += a.nbytes; return a
    ftw = take(768 * H, '<i2').reshape(768, H) / 255.0; ftb = take(H, '<i2') / 255.0
    ow = take(NB * 2 * H, '<i2').reshape(NB, 2 * H) / 64.0; ob = take(NB, '<i4') / (255.0 * 64)
    return ftw.astype(np.float32), ftb.astype(np.float32), ow.astype(np.float32), ob.astype(np.float32)

def forward_np(params, b, stm):
    """float forward; returns centipawns from side-to-move view (the engine's integer result is this, up to rounding)."""
    ftw, ftb, ow, ob = params; idx = feat_idx(b); n = b.shape[0]
    W = np.vstack([ftw, np.zeros((1, H), np.float32)])
    acc = np.stack([W[idx[:, g]].sum(axis=1) + ftb for g in range(2)], axis=1)  # (N,2,H)
    stm = np.asarray(stm); us = acc[np.arange(n), stm]; th = acc[np.arange(n), 1 - stm]
    x = np.concatenate([np.clip(us, 0, 1), np.clip(th, 0, 1)], axis=1); k = bucket(b)
    return 400.0 * ((x * ow[k]).sum(axis=1) + ob[k])
