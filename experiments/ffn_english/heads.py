"""Five corrections, batched across the 26 layers for training, same parameters at replay."""
import torch
from torch import nn
import torch.nn.functional as F

WIDTHS={"A":64,"B":35,"C":43,"D":20,"E":64}
L=26

def parameter(d,r):
    return nn.Parameter(torch.randn(L,d,r)/d**.5)

class Head(nn.Module):
    def __init__(self,kind):
        super().__init__()
        self.kind=kind
        r=WIDTHS[kind]
        count=2 if kind=="C" else 1
        self.w1=parameter(4096 if kind=="B" else 1536,count*r)
        self.a=nn.Parameter(torch.zeros(L,1,count*r))
        out=8192 if kind=="D" else 1536
        self.w2=nn.Parameter(torch.randn(L,r,out)*.002)
        self.b=nn.Parameter(torch.zeros(L,1,out))
        if kind in ("D","E"):
            self.enc=nn.Linear(3072,64)
            self.side=parameter(64,r)
        if kind=="E":
            self.carry=parameter(64,r)
            self.mix=nn.Parameter(torch.ones(L,1,1))
    def initial(self,features,stats):
        if self.kind in ("D","E"):
            return self.enc((features-stats["s_mean"])/stats["s_scale"]).tanh()
        return None
    def compute(self,inputs,stats,start,j=None,state=None):
        def param(k):
            return k if j is None else k[j]
        def st(k):
            return param(stats[k])
        t=self.kind
        src="h" if t=="B" else "z"
        x=(inputs[src]-st(src+"_mean"))/st(src+"_scale")
        v=x@param(self.w1)+param(self.a)
        if t in ("D","E"):
            v=v+start@param(self.side)
        if t=="E":
            # Keep immutable s0, plus a learned-decay trace of prior pooled inputs.
            if j is None:
                decay=self.mix.sigmoid()
                state=torch.zeros_like(v[0])
                traces=[]
                update=v.tanh()
                for i in range(L):
                    traces.append(state)
                    state=state*decay[i]+(1-decay[i])*update[i]
                v=v+torch.stack(traces)@self.carry
            else:
                if state is None:
                    state=torch.zeros_like(v)
                u=param(self.mix).sigmoid()
                state,v=state*u+(1-u)*v.tanh(),v+state@param(self.carry)
        if t=="C":
            a,b=v.chunk(2,-1)
            v=a*b
        elif t!="B":
            v=F.silu(v)
        raw=v@param(self.w2)+param(self.b)
        if t!="D":
            return raw*st("gap_scale")+st("gap_mean"), state
        dg,cov=raw.chunk(2,-1)
        return (dg*st("dg_scale")+st("dg_mean"),cov*st("cov_scale")+st("cov_mean")),state

def start_features(xx):
    return torch.cat((xx[:,-1]-xx[:,0],xx.var(1,unbiased=False).sqrt()),-1)

def result(kind,pred,u,down):
    if kind=="D":
        dg,cov=pred
        return (dg*u+cov)@down.transpose(-2,-1)
    return pred
