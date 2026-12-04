"""PX 6 NNUE trainer (PyTorch, CPU is fine). usage: python tools/train.py DATA_DIR OUT.nnue [--epochs 12] [--init prev.nnue]"""
import sys, glob, argparse, numpy as np, torch
import torch.nn.functional as F
from pxnet import *
ap = argparse.ArgumentParser(); ap.add_argument('data'); ap.add_argument('out')
ap.add_argument('--epochs', type=int, default=12); ap.add_argument('--init', default=''); ap.add_argument('--lam', type=float, default=0.75)
ap.add_argument('--bs', type=int, default=16384); ap.add_argument('--lr', type=float, default=1e-3)
a = ap.parse_args(); torch.manual_seed(1); torch.set_num_threads(max(1, torch.get_num_threads()))
files = sorted(glob.glob(a.data + '/**/*.bin', recursive=True)); assert files, 'no data'
d = np.concatenate([np.fromfile(f, dtype=REC) for f in files]); n = len(d); print('positions', n, flush=True)
perm = np.random.default_rng(1).permutation(n); d = d[perm]; nv = max(1000, n // 50); val, tr = d[:nv], d[nv:]

class Net(torch.nn.Module):
    def __init__(s):
        super().__init__()
        s.ftw = torch.nn.Parameter(torch.randn(769, H) * 0.05); s.ftb = torch.nn.Parameter(torch.zeros(H))
        s.ow = torch.nn.Parameter(torch.randn(NB, 2 * H) * 0.05); s.ob = torch.nn.Parameter(torch.zeros(NB))
    def forward(s, idx, stm, bk):
        W = torch.cat([s.ftw[:768], torch.zeros(1, H)], 0)           # index 768 = empty square
        acc = torch.stack([F.embedding_bag(idx[:, 0], W, mode='sum'), F.embedding_bag(idx[:, 1], W, mode='sum')], 1) + s.ftb   # (B,2,H)
        r = torch.arange(len(stm)); us = acc[r, stm]; th = acc[r, 1 - stm]
        x = torch.cat([us.clamp(0, 1), th.clamp(0, 1)], 1)
        return (x * s.ow[bk]).sum(1) + s.ob[bk]
net = Net()
if a.init:
    f, b, o, ob = read_net(a.init)
    with torch.no_grad():
        net.ftw[:768] = torch.from_numpy(f); net.ftb[:] = torch.from_numpy(b); net.ow[:] = torch.from_numpy(o); net.ob[:] = torch.from_numpy(ob)
    print('init from', a.init)

def batch(x):
    b = x['b']; idx = torch.from_numpy(feat_idx(b)); stm = torch.from_numpy(x['stm'].astype(np.int64)); bk = torch.from_numpy(bucket(b))
    sc = torch.from_numpy(x['score'].astype(np.float32)); res = torch.from_numpy(x['res'].astype(np.float32) / 2)
    t = a.lam * torch.sigmoid(sc / 400) + (1 - a.lam) * res
    return idx, stm, bk, t
def loss_on(x):
    idx, stm, bk, t = batch(x); return ((torch.sigmoid(net(idx, stm, bk)) - t) ** 2).mean()

opt = torch.optim.Adam(net.parameters(), lr=a.lr); steps = a.epochs * max(1, len(tr) // a.bs); sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
for ep in range(a.epochs):
    p = np.random.permutation(len(tr)); tot = 0; cnt = 0
    for i in range(0, len(tr) - a.bs + 1, a.bs):
        l = loss_on(tr[p[i:i + a.bs]]); opt.zero_grad(); l.backward(); opt.step(); sched.step()
        with torch.no_grad(): net.ftw.clamp_(-1.98, 1.98); net.ftb.clamp_(-1.98, 1.98); net.ow.clamp_(-7.9, 7.9)
        tot += l.item(); cnt += 1
    with torch.no_grad(): vl = np.mean([loss_on(val[j:j + 8192]).item() for j in range(0, len(val), 8192)])
    print(f'epoch {ep + 1}/{a.epochs} train {tot / max(cnt, 1):.5f} val {vl:.5f}', flush=True)
write_net(a.out, net.ftw[:768].detach().numpy(), net.ftb.detach().numpy(), net.ow.detach().numpy(), net.ob.detach().numpy())
print('wrote', a.out)
