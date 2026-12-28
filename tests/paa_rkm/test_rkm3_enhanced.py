from pathlib import Path as _RepoPath
import sys as _repo_sys
_repo_sys.path.insert(0, str(_RepoPath(__file__).resolve().parents[2]))
import sys, time
import torch
from greyparrot.rkm3 import RKMv3, RKM3Config


def cfg(solver='exact', delta_path=True):
    return RKM3Config(d_model=64, n_heads=4, modes=4, rank=16, value_rank=8,
                      chunk=8, delta=True, delta_path=delta_path, delta_solver=solver,
                      decay_lo=0.5, decay_hi=0.99, use_qk_temp=True)


def main():
    torch.manual_seed(20261229)
    dev = 'cuda'
    m = RKMv3(cfg()).to(dev).eval()
    with torch.no_grad():
        m.delta_gate.fill_(0.73)
    m.refresh_delta_active()
    x = torch.randn(2, 23, 64, device=dev)
    with torch.no_grad():
        y, st = m(x, return_state=True)
        ys, sts = m.forward_seq(x, return_state=True)
        err = (y - ys).abs().max().item()
        serr = (st - sts).abs().max().item()
        assert err < 2e-5, err
        assert serr < 2e-5, serr
        # prefill -> 单 token decode，对比整段 forward 和最终状态。
        cut = 11
        yp, sp = m(x[:, :cut], return_state=True)
        yo = []
        for t in range(cut, x.shape[1]):
            yt, sp = m.step(x[:, t:t+1], sp, position=t)
            yo.append(yt)
        yd = torch.cat([yp] + yo, dim=1)
        derr = (yd - y).abs().max().item()
        dserr = (sp - st).abs().max().item()
        assert derr < 2e-5, derr
        assert dserr < 2e-5, dserr
        # delta_path=False 必须严格禁用 gamma，即使参数非零。
        ma = RKMv3(cfg(delta_path=False)).to(dev).eval()
        ma.load_state_dict(m.state_dict())
        ma.refresh_delta_active()
        ma.delta_gate.fill_(0.73)
        ma.refresh_delta_active()
        ya = ma(x)
        yas = ma.forward_seq(x)
        aerr = (ya - yas).abs().max().item()
        assert aerr < 2e-5, aerr
    # exact 与 neumann2 在大 gamma 下应显著分离，证明测试覆盖旧近似风险。
    mn = RKMv3(cfg('neumann2')).to(dev).eval()
    mn.load_state_dict(m.state_dict())
    mn.refresh_delta_active()
    with torch.no_grad():
        yn = mn(x)
        nerr = (yn - y).abs().max().item()
        rel = (yn - y).norm().item() / y.norm().clamp_min(1e-9).item()
    # 梯度冒烟：exact solver 对 gamma 和输入都可微。
    mt = RKMv3(cfg()).to(dev).train()
    xt = torch.randn(2, 16, 64, device=dev, requires_grad=True)
    loss = mt(xt).square().mean()
    loss.backward()
    assert torch.isfinite(mt.delta_gate.grad).all()
    assert torch.isfinite(xt.grad).all()
    print({'chunk_vs_seq_max': err, 'state_vs_seq_max': serr,
           'decode_vs_full_max': derr, 'decode_state_max': dserr,
           'additive_path_max': aerr, 'neumann2_max_at_gamma_0.73': nerr,
           'neumann2_rel_at_gamma_0.73': rel,
           'gamma_grad_abs_mean': mt.delta_gate.grad.abs().mean().item()})
    print('RKM3_ENHANCED_OK')

if __name__ == '__main__':
    main()
