import torch
import torch.nn.functional as F

from .paa_linear import PAALinearFusion

class PAALinearStream(PAALinearFusion):
    """PAA-L 流式槽位状态版：不预生成全序列 Wm/f 特征矩阵。"""
    def _lin_attn(self, q, vst, kidx, kw):
        B,T,H,dh=q.shape;S=self.cfg.basis_slots;dev=q.device;dt=q.dtype
        g=torch.arange(H,device=dev)%self.cfg.groups;psi=F.elu(self.basis[g].float())+1.0
        C=max(1,self.rd_chunk)
        A=torch.zeros(B,H,S,dh,device=dev,dtype=torch.float32)
        Z=torch.zeros(B,H,S,device=dev,dtype=torch.float32)
        out=torch.empty(B,H,T,dh,device=dev,dtype=torch.float32)
        for c0 in range(0,T,C):
            c1=min(T,c0+C);c=c1-c0
            qc=q[:,c0:c1].permute(0,2,1,3).float().contiguous()
            fc=torch.einsum('bhcd,hsd->bhcs',F.elu(qc)+1.0,psi)
            kc=kidx[:,c0:c1].permute(0,2,1,3).long()
            wc=kw[:,c0:c1].permute(0,2,1,3).float()
            Wm=torch.zeros(B,H,c,S,device=dev,dtype=torch.float32)
            Wm.scatter_add_(3,kc,wc)
            vc=vst[:,c0:c1].permute(0,2,1,3).float().contiguous()
            num=fc@A;den=(fc*Z.unsqueeze(2)).sum(-1)
            sc=fc@Wm.transpose(-1,-2)
            cm=torch.arange(c,device=dev)
            sc=sc.masked_fill(cm[None,:]>cm[:,None],0.0)
            num=num+sc@vc;den=den+sc.sum(-1)
            out[:,:,c0:c1]=num/den.clamp_min(1e-6).unsqueeze(-1)
            A=A+Wm.transpose(-1,-2)@vc;Z=Z+Wm.sum(2)
        return out.to(dt).permute(0,2,1,3).contiguous()
