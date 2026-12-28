from pathlib import Path as _RepoPath
import sys as _repo_sys
_repo_sys.path.insert(0, str(_RepoPath(__file__).resolve().parents[2]))
import argparse, sys, time
import torch
from greyparrot.paa import PAATableConfig
from greyparrot.paa_w import PAAW
from greyparrot.rkm3 import RKMv3, RKM3Config
from greyparrot.paa_rkm_graph import PAAWGraph, RKM3Graph


def paa_test(bench=False):
    torch.manual_seed(41)
    cfg = PAATableConfig(d_model=96, n_heads=4, window=8, basis_slots=32, top_k=2,
                         groups=2, fallback_threshold=1e9, internal_norm=True, use_rel_pos=True)
    m = PAAW(cfg, code_window=16, chunk=32).cuda().eval()
    x = torch.randn(2, 53, 96, device='cuda'); cut = 21
    with torch.no_grad():
        yp, st = m(x[:, :cut], return_state=True)
        ref_state = type(st)(**{k:(v.clone() if torch.is_tensor(v) else v) for k,v in vars(st).items()})
        graph = PAAWGraph(m, st, x[:, cut:cut+1])
        ys = [yp]
        for t in range(cut, x.shape[1]):
            ys.append(graph.step(x[:, t:t+1]).clone())
        yg = torch.cat(ys, 1); yr = m(x)
        err = (yg-yr).abs().max().item(); assert err < 3e-4, err
        se = ref_state
        for t in range(cut, x.shape[1]):
            _, se = m.step(x[:, t:t+1], se)
        serr = max((((getattr(se,k) != getattr(graph.state,k)).float().max().item())
                    if v.dtype == torch.bool else (getattr(se,k)-getattr(graph.state,k)).abs().max().item())
                   for k,v in vars(se).items() if torch.is_tensor(v) and v.numel())
        assert serr < 1e-5, serr
    print({'paa_w_graph_vs_full':err, 'paa_w_graph_state':serr})
    if bench:
        cfg = PAATableConfig(d_model=128,n_heads=4,window=64,basis_slots=32,top_k=2,groups=2,
                             fallback_threshold=1e9,internal_norm=True,use_rel_pos=True)
        for B in [1,4]:
            m=PAAW(cfg,code_window=512,chunk=256).cuda().eval()
            x=torch.randn(B,600,128,device='cuda')
            with torch.no_grad():
                _,st=m(x[:,:512],return_state=True)
                g=PAAWGraph(m,st,x[:,512:513])
                def eager():
                    s=type(st)(**{k:(v.clone() if torch.is_tensor(v) else v) for k,v in vars(st).items()})
                    for t in range(512,600): m.step(x[:,t:t+1],s)
                def graphed():
                    g.load_prefill_state(st)
                    for t in range(512,600): g.step(x[:,t:t+1])
                for _ in range(2): eager();graphed()
                torch.cuda.synchronize();t0=time.time();eager();torch.cuda.synchronize();te=time.time()-t0
                torch.cuda.synchronize();t0=time.time();graphed();torch.cuda.synchronize();tg=time.time()-t0
                print({'paa_w_decode_B':B,'eager_ms':te/88*1e3,'graph_ms':tg/88*1e3,'speedup':te/tg})

def rkm_test(bench=False):
    torch.manual_seed(42)
    cfg=RKM3Config(d_model=64,n_heads=4,modes=4,rank=16,value_rank=8,chunk=8,
                   delta=True,delta_path=True,delta_solver='exact',decay_lo=.5,decay_hi=.99)
    m=RKMv3(cfg).cuda().eval()
    with torch.no_grad(): m.delta_gate.fill_(.73)
    m.refresh_delta_active()
    x=torch.randn(2,37,64,device='cuda');cut=13
    with torch.no_grad():
        yp,st=m(x[:,:cut],return_state=True)
        g=RKM3Graph(m,st,cut,x[:,cut:cut+1]);ys=[yp]
        for t in range(cut,x.shape[1]):ys.append(g.step(x[:,t:t+1]).clone())
        yg=torch.cat(ys,1);yr, sr=m(x,return_state=True)
        err=(yg-yr).abs().max().item();serr=(g.state-sr).abs().max().item()
        assert err<3e-5,err;assert serr<3e-5,serr
    print({'rkm_graph_vs_full':err,'rkm_graph_state':serr,'position':int(g.next_position)})
    if bench:
        cfg.d_model=128
        for B in [1,4]:
            m=RKMv3(cfg).cuda().eval()
            with torch.no_grad(): m.delta_gate.fill_(.1)
            m.refresh_delta_active()
            x=torch.randn(B,128,128,device='cuda')
            with torch.no_grad():
                _,st=m(x[:,:40],return_state=True);g=RKM3Graph(m,st,40,x[:,40:41])
                def eager():
                    s=st.clone()
                    for t in range(40,128):_,s=m.step(x[:,t:t+1],s,position=t)
                def graphed():
                    g.load_prefill_state(st,40)
                    for t in range(40,128):g.step(x[:,t:t+1])
                for _ in range(2):eager();graphed()
                torch.cuda.synchronize();t0=time.time();eager();torch.cuda.synchronize();te=time.time()-t0
                torch.cuda.synchronize();t0=time.time();graphed();torch.cuda.synchronize();tg=time.time()-t0
                print({'rkm_decode_B':B,'eager_ms':te/88*1e3,'graph_ms':tg/88*1e3,'speedup':te/tg})

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--bench',action='store_true');a=ap.parse_args()
    paa_test(a.bench);rkm_test(a.bench);print('PAA_RKM_GRAPH_OK')
