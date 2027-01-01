from pathlib import Path as _RepoPath
import sys as _repo_sys
_repo_sys.path.insert(0, str(_RepoPath(__file__).resolve().parents[2]))
import time
import torch

from greyparrot.rkm import RKMv2, RKMConfig
from greyparrot.rkm3 import RKMv3, RKM3Config
from greyparrot.rkm_fast import RKMv2Fast, RKMv3Fast, RKM3FastConfig


def _bench(fn, warmup=3, rep=10):
    for _ in range(warmup):
        fn()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(rep):
        fn()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    return (time.perf_counter() - t0) / rep * 1000


def main():
    torch.manual_seed(20261231)
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    D = dict(d_model=64 if dev == 'cpu' else 128, n_heads=4, modes=4, rank=16, value_rank=8)
    T = 96 if dev == 'cpu' else 512

    # ---- 1. additive 路径：fast 与原版一致，且对 chunk 大小不敏感 ----
    m2 = RKMv2(RKMConfig(chunk=64, scan_impl='matmul', **D)).to(dev).eval()
    m2f = RKMv2Fast(RKMConfig(chunk=64, scan_impl='matmul', **D)).to(dev).eval()
    m3 = RKMv3(RKM3Config(chunk=64, **D)).to(dev).eval()
    m3f = RKMv3Fast(RKM3Config(chunk=64, **D)).to(dev).eval()
    m2f.load_state_dict(m2.state_dict())
    m3f.load_state_dict(m3.state_dict())
    for p in list(m2.parameters()) + list(m2f.parameters()) + list(m3.parameters()) + list(m3f.parameters()):
        p.requires_grad_(False)

    x = torch.randn(1, T, D['d_model'], device=dev)
    with torch.no_grad():
        o2, s2 = m2(x, return_state=True)
        o3, s3 = m3(x, return_state=True)
    for ck in (16, 64, 128, 256, 512):
        m2f.cfg.chunk = ck
        m3f.cfg.chunk = ck
        with torch.no_grad():
            o2f, s2f = m2f(x, return_state=True)
            o3f, s3f = m3f(x, return_state=True)
        e2 = max(float((o2 - o2f).abs().max()), float((s2 - s2f).abs().max()))
        e3 = max(float((o3 - o3f).abs().max()), float((s3 - s3f).abs().max()))
        assert e2 < 1e-4, (ck, e2)
        assert e3 < 1e-4, (ck, e3)
        print(f'[additive] chunk={ck:3d}  v2 maxdiff={e2:.2e}  v3 maxdiff={e3:.2e}')

    # ---- 2. delta 路径：exact 求解与顺序参考一致；neumann2 仅作兼容 ----
    xs = torch.randn(1, 32, D['d_model'], device=dev)
    with torch.no_grad():
        m3.delta_gate.fill_(0.1)
        m3.refresh_delta_active()
        m3f.cfg.delta_path = True
        m3f.cfg.delta_solver = 'exact'
        m3f.delta_gate.fill_(0.1)
        m3f.refresh_delta_active()
        m3f.cfg.chunk = 16
        od = m3f(xs)
        oref = m3f.forward_seq(xs)
        od_ref = m3(xs)
    e_seq = float((od - oref).abs().max())
    e_orig = float((od - od_ref).abs().max())
    assert e_seq < 5e-4, e_seq
    assert e_orig < 5e-4, e_orig
    print(f'[delta] fast vs forward_seq={e_seq:.2e}  fast vs RKMv3={e_orig:.2e}')

    # ---- 3. step 单 token 解码：additive 与 delta 都要和整段 forward 对齐 ----
    for tag, gam in (('additive', 0.0), ('delta0.1', 0.1)):
        with torch.no_grad():
            m3f.cfg.delta_path = None
            m3f.delta_gate.fill_(gam)
            m3f.refresh_delta_active()
            m3f.cfg.chunk = 16
            xd = xs if gam > 0 else x[:, :T // 2]
            of = m3f(xd) if gam == 0.0 else m3f.forward_seq(xd)
            st, outs = None, []
            for t in range(xd.shape[1]):
                o, st = m3f.step(xd[:, t:t + 1], st, t)
                outs.append(o)
            ostep = torch.cat(outs, dim=1)
        e_step = float((of - ostep).abs().max())
        assert e_step < 1e-4, (tag, e_step)
        print(f'[step:{tag}] maxdiff={e_step:.2e}')

    # 分两段 prefill + 续 decode 的状态交接
    with torch.no_grad():
        m3f.cfg.delta_path = None
        m3f.delta_gate.fill_(0.0)
        m3f.refresh_delta_active()
        y1, s1 = m3f(xs[:, :16], return_state=True)
        y2, s2b = m3f(xs[:, 16:], s1, position_offset=16, return_state=True)
    e_cont = float((torch.cat([y1, y2], 1) - m3f.forward_seq(xs)).abs().max())
    assert e_cont < 1e-4, e_cont
    print(f'[state handoff] maxdiff={e_cont:.2e}')

    # ---- 4. 梯度一致性（训练可用性）+ gamma 从 0 可学 ----
    D2 = dict(D)
    m3t = RKMv3(RKM3Config(chunk=16, **D2)).to(dev).train()
    m3ft = RKMv3Fast(RKM3Config(chunk=16, **D2)).to(dev).train()
    m3ft.load_state_dict(m3t.state_dict())
    xg = torch.randn(2, 48, D2['d_model'], device=dev)
    l1 = m3t(xg).pow(2).mean()
    l2 = m3ft(xg).pow(2).mean()
    l1.backward()
    l2.backward()
    pairs = [(a, b) for a, b in zip(m3t.parameters(), m3ft.parameters())
             if a.grad is not None and b.grad is not None]
    gdiff = max(float((a.grad - b.grad).abs().max()) for a, b in pairs)
    l1v, l2v = float(l1.detach()), float(l2.detach())
    assert abs(l1v - l2v) < 1e-5 and gdiff < 1e-4, (l1v, l2v, gdiff)
    print(f'[grad] loss diff={abs(l1v - l2v):.2e}  max grad diff={gdiff:.2e}  '
          f'({len(pairs)} params)')

    mg = RKMv3Fast(RKM3FastConfig(chunk=16, delta=True, delta_path=True, delta_solver='exact', **D2)).to(dev).train()
    assert float(mg.delta_gate.detach().abs().max()) == 0.0
    mg(xg[:1, :24]).pow(2).mean().backward()
    assert mg.delta_gate.grad is not None and float(mg.delta_gate.grad.abs().max()) > 0.0
    print(f'[delta-grad] gamma=0 grad max={float(mg.delta_gate.grad.abs().max()):.2e} (straight-through)')

    # ---- 5. 性能（仅 CUDA） ----
    if dev == 'cuda':
        m3.cfg.chunk = 64
        for Tt in (512, 2048, 8192):
            xx = torch.randn(1, Tt, D['d_model'], device='cuda')
            t_o = _bench(lambda: m3(xx))
            m3f.cfg.chunk = 128
            t_f = _bench(lambda: m3f(xx))
            print(f'[bench] T={Tt:5d}  orig={t_o:7.2f}ms  fast={t_f:5.2f}ms  speedup={t_o / t_f:5.1f}x')
    print('RKM_FAST_OK')


if __name__ == '__main__':
    main()
