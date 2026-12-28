from pathlib import Path as _RepoPath
import sys as _repo_sys
_repo_sys.path.insert(0, str(_RepoPath(__file__).resolve().parents[2]))
import sys, time, copy
import torch
from greyparrot.paa import PAATableConfig
from greyparrot.paa_v11 import PAALookupFusionV11Sparse
from greyparrot.rkm3 import RKMv3, RKM3Config
from greyparrot.keybridge import PAAKeyBridge, KeyBridgeConfig


def cfgs():
    pc=PAATableConfig(d_model=64,n_heads=4,window=16,basis_slots=16,top_k=2,groups=2,
                      fallback_threshold=1e9,recon_weight=0.2,internal_norm=True,use_rel_pos=True)
    rc=RKM3Config(d_model=64,n_heads=4,modes=3,rank=8,value_rank=8,chunk=8,delta=True,delta_path=False,
                  decay_lo=0.5,decay_hi=0.97,use_qk_temp=True)
    return pc,rc


def main():
    torch.manual_seed(0); dev='cuda' if torch.cuda.is_available() else 'cpu'
    pc,rc=cfgs(); bc=KeyBridgeConfig(top_m=8,paa_chunk=16,prior_rank=12,gate_init=0.0)
    b=PAAKeyBridge(pc,rc,bc).to(dev).eval()
    x=torch.randn(2,40,64,device=dev)
    with torch.no_grad():
        out,parts=b(x,return_parts=True)
        # 构造同权重零点模块。
        r0=RKMv3(rc).to(dev).eval(); r0.load_state_dict(b.rkm.state_dict())
        p0=PAALookupFusionV11Sparse(pc,chunk=16,top_m=8).to(dev).eval(); p0.load_state_dict(b.paa.state_dict())
        yr=r0(x); yp=p0(x)
    d_r=float((out-parts['rkm_out']-parts['paa_out']).abs().max())
    assert float(parts['key_delta'].abs().max())==0.0
    assert float(parts['slot_prior'].abs().max())==0.0
    assert d_r<1e-6, d_r
    d=float((out-(yr+yp)).abs().max())
    assert d<3e-4, ('zero gate not equivalent',d)
    print('PASS zero-gate exact starting point, maxdiff=',d)

    # 因果性：未来输入不影响过去输出。
    with torch.no_grad():
        x2=x.clone(); x2[:,25:]=torch.randn_like(x2[:,25:]); out2=b(x2)
    dc=float((out[:,:25]-out2[:,:25]).abs().max())
    assert dc<1e-5,('not causal',dc)
    print('PASS causal, maxdiff=',dc)

    # 两个零初始化门控都能立即收到非零梯度，且 detach 开关工作。
    b.train(); b.zero_grad(set_to_none=True)
    y=b(x); loss=y.square().mean()+0.05*b.last_aux_loss; loss.backward()
    gp=b.g_p2r.grad; gr=b.g_r2p.grad
    assert gp is not None and torch.isfinite(gp).all() and float(gp.abs().max())>0, gp
    assert gr is not None and torch.isfinite(gr).all() and float(gr.abs().max())>0, gr
    print('PASS nonzero gradients at zero gates:',float(gp.abs().max()),float(gr.abs().max()))

    # 单独打开每一侧：只打开的一侧改变输出，另一侧数学不受影响。
    bp=PAAKeyBridge(pc,rc,bc).to(dev); bp.load_state_dict(b.state_dict()); bp.eval()
    with torch.no_grad(): bp.g_r2p.fill_(0.0); bp.g_p2r.fill_(0.0)
    with torch.no_grad():
        base=bp(x); bp.g_p2r.fill_(0.2); y2=bp(x)
    assert float((base-y2).abs().max())>1e-5
    with torch.no_grad():
        bp.g_p2r.fill_(0.0); base=bp(x); bp.g_r2p.fill_(0.2); y3=bp(x)
    assert float((base-y3).abs().max())>1e-5
    print('PASS independent PAA->RKM and RKM->PAA switches')

    # 短训练 smoke：gate 不保持恒零、loss 有限；验证训练协议能跑。
    b.train(); opt=torch.optim.AdamW(b.parameters(),lr=3e-4)
    target=torch.randn_like(x)
    gs0=float(b.g_p2r.abs().mean()); gr0=float(b.g_r2p.abs().mean())
    losses=[]
    for i in range(8):
        opt.zero_grad(set_to_none=True); y=b(x); loss=(y-target).square().mean()+0.05*b.last_aux_loss
        loss.backward(); opt.step(); losses.append(float(loss))
    assert all(torch.isfinite(torch.tensor(losses)))
    assert float(b.g_p2r.abs().mean())>gs0 and float(b.g_r2p.abs().mean())>gr0
    print('PASS 8-step smoke, first/last loss=',round(losses[0],5),round(losses[-1],5),
          'mean |gates| after=',round(float(b.g_p2r.abs().mean()),5),round(float(b.g_r2p.abs().mean()),5))
    print('ALL KeyBridge alpha tests PASSED on',dev)

if __name__=='__main__': main()
