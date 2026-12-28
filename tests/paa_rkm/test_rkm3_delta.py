from pathlib import Path as _RepoPath
import sys as _repo_sys
_repo_sys.path.insert(0, str(_RepoPath(__file__).resolve().parents[2]))
import sys, copy
import torch
from greyparrot.rkm3 import RKMv3, RKM3Config


def make_cfg(delta_path=None):
    return RKM3Config(d_model=64, n_heads=2, modes=3, rank=8, value_rank=6,
                      chunk=8, decay_lo=0.5, decay_hi=0.95, delta=True,
                      delta_path=delta_path, use_qk_temp=True)


def main():
    torch.manual_seed(0); dev='cuda' if torch.cuda.is_available() else 'cpu'
    x=torch.randn(2,24,64,device=dev)

    # 1. gamma=0、显式 delta_path=True：初始数学等价加性路径。
    m_add=RKMv3(make_cfg(delta_path=False)).to(dev).eval()
    m_delta=RKMv3(make_cfg(delta_path=True)).to(dev).eval()
    m_delta.load_state_dict(m_add.state_dict())
    with torch.no_grad():
        ya=m_add(x); yd=m_delta(x)
    d=float((ya-yd).abs().max().item())
    assert d<2e-5, ('gamma0 additive vs delta path',d)
    print('PASS gamma=0 additive equivalence, maxdiff=',d)

    # 2. gamma>0 时 chunk delta 路径可运行且与逐 token reference 接近；反传能给 gamma 梯度。
    m=RKMv3(make_cfg(delta_path=True)).to(dev).train()
    with torch.no_grad(): m.delta_gate.fill_(0.05)
    m.refresh_delta_active()
    assert m._delta_active
    y=m(x)
    with torch.no_grad(): ys=m.forward_seq(x)
    rel=float(((y-ys).abs().max()/(ys.abs().max()+1e-6)).item())
    assert torch.isfinite(y).all() and rel<0.05, ('delta chunk vs seq',rel)
    loss=y.square().mean(); loss.backward()
    g=m.delta_gate.grad
    assert g is not None and torch.isfinite(g).all() and float(g.abs().max())>0
    print('PASS delta branch works, gamma grad finite/nonzero, rel_to_seq=',rel)

    # 3. gamma 从 0 开始学习：delta_path=True 时 0 点有非零梯度，旧加性路径没有。
    m0=RKMv3(make_cfg(delta_path=True)).to(dev).train()
    y0=m0(x); y0.square().mean().backward()
    assert m0.delta_gate.grad is not None and float(m0.delta_gate.grad.abs().max())>0
    print('PASS gamma can learn from exact zero')

    # 4. load_state_dict 后路径标志刷新：legacy None 模式在 gamma>0 时不会静默退回加性。
    legacy=RKMv3(make_cfg(delta_path=None)).to(dev)
    legacy.load_state_dict(m.state_dict())  # gamma=0.05
    assert legacy._delta_active is True
    with torch.no_grad(): yl=legacy(x)
    assert torch.isfinite(yl).all()
    legacy_false=RKMv3(make_cfg(delta_path=False)).to(dev)
    legacy_false.load_state_dict(m.state_dict())
    assert legacy_false._delta_active is False
    print('PASS load_state_dict path-state synchronization')
    print('ALL RKMv3 delta tests PASSED on',dev)

if __name__=='__main__': main()
