from pathlib import Path as _RepoPath
import sys as _repo_sys
_repo_sys.path.insert(0, str(_RepoPath(__file__).resolve().parents[2]))
import sys, copy, math
import torch
from greyparrot.paa import PAALookupFusion, PAATableConfig
from greyparrot.paa_v11 import PAALookupFusionV11
from greyparrot.paa_v12 import PAALookupFusionV12, PAA12CandidateGraph


def cfg():
    return PAATableConfig(d_model=96, n_heads=4, window=16, basis_slots=32, top_k=2,
                          groups=2, fallback_threshold=1e9, recon_weight=0.5,
                          internal_norm=True, use_rel_pos=True)


def maxdiff(a,b): return float((a-b).abs().max().item())


def main():
    torch.manual_seed(0); dev='cuda' if torch.cuda.is_available() else 'cpu'
    c=cfg()
    m=PAALookupFusionV12(c,train_chunk=256,prefill_chunk=512).to(dev).eval()
    assert m.current_chunk()==512
    m.train(); assert m.current_chunk()==256; m.eval()
    ref=PAALookupFusionV11(c,chunk=512).to(dev).eval(); ref.load_state_dict(m.state_dict())

    # 1. 与 PAA1.1 精确输出等价，覆盖短段和跨 chunk。
    for T in (1,7,16,17,65,137):
        x=torch.randn(2,T,c.d_model,device=dev)
        with torch.no_grad(): a=m(x); b=ref(x)
        assert maxdiff(a,b)<2e-5,(T,maxdiff(a,b))
    print('PASS prefill exact == V11')

    # 2. prefill -> step 与整段精确读出一致；非零 position_offset、跨 W 和极短段。
    x=torch.randn(1,109,c.d_model,device=dev)
    with torch.no_grad(): full=m(x)
    for cut,off in [(1,0),(3,41),(16,0),(17,123),(65,7),(100,19)]:
        o1,st=m.prefill(x[:,:cut],position_offset=off)
        outs=[o1]
        for t in range(cut,109):
            o,st=m.step(x[:,t:t+1],st)
            outs.append(o)
        y=torch.cat(outs,1)
        d=maxdiff(y,full)
        assert d<3e-5,('prefill-step',cut,off,d)
        assert int(st.next_position.item())==off+109
    print('PASS prefill -> exact step, offsets/short prefixes')

    # 3. 分段 prefill（state 非 None 时 reference 连续推进）与整段一致。
    st=None; outs=[]; pos=53
    for a,b in [(0,11),(11,16),(16,40),(40,41),(41,109)]:
        y,st=m.forward(x[:,a:b],state=st,return_state=True,position_offset=pos if st is None else 0)
        outs.append(y)
    assert maxdiff(torch.cat(outs,1),full)<4e-5
    print('PASS segmented prefill')

    # 4. 稀疏 step 在 top_m=S 时覆盖全部槽位，与精确读法一致。
    o1,st=m.prefill(x[:,:37],position_offset=11); ys=[]
    with torch.no_grad():
        for t in range(37,80):
            o,st=m.step_sparse(x[:,t:t+1],st,top_m=c.basis_slots); ys.append(o)
    d=maxdiff(torch.cat(ys,1),full[:,37:80])
    assert d<3e-5,('topm=S',d)
    print('PASS sparse-step top_m=S == exact')

    # 5. 因果性。
    m2=copy.deepcopy(m).eval()
    with torch.no_grad():
        a=m2(x); x2=x.clone(); x2[:,60:]=torch.randn_like(x2[:,60:]); b=m2(x2)
    assert maxdiff(a[:,:60],b[:,:60])<1e-6
    print('PASS causal')

    # 6. Graph 与同一无截断稀疏 reference 对齐（验证 dropped==0 后才比较）。
    # threshold 默认已是 1e9，exact_off 显式确认。
    dec=PAA12CandidateGraph(m,B=1,Nmax=256,Mx=128,top_m=16,allow_exact_off=True)
    o1,st=m.prefill(x[:,:37],position_offset=0)
    dec.load_prefill_state(st)
    # 普通 eager V11Decode 对齐同一手工状态；Mx=128 大于本测试候选数。
    refst=copy.deepcopy(st, memo={}) if False else type(st)(**{k: (v.clone() if torch.is_tensor(v) else v) for k,v in vars(st).items()}); ye=[]
    with torch.no_grad():
        for t in range(37,85):
            o,refst=m.step_sparse(x[:,t:t+1],refst,top_m=16); ye.append(o)
    # 重新从同一 state 跑 dec.step，逐 token 验证。
    dec=PAA12CandidateGraph(m,B=1,Nmax=256,Mx=128,top_m=16,allow_exact_off=True)
    dec.load_prefill_state(st)
    yg=[]; max_drop=0
    with torch.no_grad():
        for t in range(37,85):
            yg.append(dec.step_checked(x[:,t:t+1])); max_drop=max(max_drop,int(dec.last_dropped.max().item()))
    assert max_drop==0, f'test budget insufficient: dropped={max_drop}'
    d=maxdiff(torch.cat(yg,1),torch.cat(ye,1))
    assert d<3e-4,('graph mismatch',d)
    print('PASS candidate graph == untruncated sparse reference when dropped=0, maxdiff=',d)

    # 7. Nmax 防越界。
    dec.n.fill_(dec.Nmax)
    try:
        dec.step_checked(x[:,:1]); raise AssertionError('should reject overflow')
    except RuntimeError:
        pass
    print('PASS Nmax guard')

    # 8. bf16 autocast 训练 fwd+bwd 与 prefill 推理。
    mb=PAALookupFusionV12(c,train_chunk=256,prefill_chunk=512).to(dev)
    xb=torch.randn(2,130,c.d_model,device=dev,requires_grad=True)
    with torch.autocast('cuda',dtype=torch.bfloat16,enabled=(dev=='cuda')):
        y=mb(xb); loss=y.float().square().mean()+mb.last_aux_loss.float()
    loss.backward()
    assert torch.isfinite(loss) and xb.grad is not None and torch.isfinite(xb.grad).all()
    print('PASS autocast fwd+bwd')
    # 8b. 强制部分 exact 回退时，prefill->step 仍一致（本地 CPU 快速逻辑测试亦可运行）。
    ce=copy.deepcopy(c);ce.fallback_threshold=0.02
    me=PAALookupFusionV12(ce,train_chunk=32,prefill_chunk=32).to(dev).eval()
    xe=torch.randn(1,43,ce.d_model,device=dev)
    with torch.no_grad():
        fe=me(xe)
        o1,st=me.prefill(xe[:,:13],position_offset=17);ys=[o1]
        for t in range(13,43):
            o,st=me.step(xe[:,t:t+1],st);ys.append(o)
        assert maxdiff(torch.cat(ys,1),fe)<4e-5
        assert int(st.eused)>0
    print('PASS exact fallback pool prefill -> step')
    print('ALL PAA 1.2 Core alpha tests PASSED on',dev)

if __name__=='__main__': main()
