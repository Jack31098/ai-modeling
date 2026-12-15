"""One causal prefix replay. Only the FFN update is shared, residual and KV remain fine."""
from experiments.ffn_english.backbone import model, prepare, preffn, ffn, decode, mat, INNER, K
from experiments.ffn_english.replay import masks, measures, inner
from experiments.ffn_english.merge_b import merged_down
from experiments.ffn_english.collect import batch_ids
from experiments.ffn_english.data import N, PREFIX, WORK, dataset
from pathlib import Path
import torch
from torch.nn import functional as F
import time, json, hashlib

RUN="g35-s32-20261215"
CACHE=WORK.parent/RUN
OUT=Path(__file__).parent/"results"
SAVE=OUT.parents[2]/"models"/RUN
for d in (CACHE,OUT,SAVE):
    d.mkdir(exist_ok=True,parents=True)
L,R,S=len(INNER),35,32
def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()
def write(path,r):
    p=path.with_suffix(".tmp")
    p.write_text(json.dumps(r,ensure_ascii=False,allow_nan=False,indent=1)+"\n","utf8")
    p.replace(path)

def unit(x):
    return x*(x.square().mean(-1,keepdim=True)+1e-6).rsqrt()

def sketch(q,P,ordered):
    if ordered:
        t=(3*(q[:,3]-q[:,0])+q[:,2]-q[:,1])*.1
    else:
        t=q.mean(1)
    return unit(t@P)

def features(v,s):
    return torch.cat([unit(v),s,torch.ones_like(v[:,:1])],-1)

def shuffle_index(c,device):
    # After prefix closure only. Rotate donors at the same ordinal, fall back to
    # a previous group when only one prefix is that long. No paired-answer donors.
    counts=c.tolist()
    starts=[0]
    for n in counts:
        starts.append(starts[-1]+n)
    ix=[]
    for i,n in enumerate(counts):
        for j in range(n):
            donors=[(i+k)%len(counts) for k in range(max(1,len(counts)//2),len(counts)+1)]
            donor=next((t for t in donors if t!=i and counts[t]>j),None)
            ix.append(starts[donor]+j if donor is not None else starts[i]+max(j-1,0))
    return torch.tensor(ix,device=device)

class Engine:
    def __init__(self,device="cuda",*,compact_only=False):
        torch.set_num_threads(6)
        self.model=model(device)
        self.w=w=self.model.w
        def load(filename):
            return torch.load(WORK/filename,weights_only=True,map_location=device)
        self.st=st=load("stats.pt")
        self.B=p=load("B.pt")
        self.P=torch.randn(1536,S,generator=torch.Generator().manual_seed(1009)).to(device)/1536**.5
        self.weights=[]
        for j,name in enumerate(INNER):
            D=w[name+".fc2.weight"]
            M,b=(None,None) if compact_only else merged_down(D,p,st,j,.25)
            # Absorb affine calibrations into the frozen rank factors once.
            A=p["w1"][j]/st["h_scale"][j]
            a=p["a"][j]-st["h_mean"][j]@A
            C=p["w2"][j]*st["gap_scale"][j]
            self.weights.append((M,b,A,a,C) if compact_only else (M.float(),b.float(),A,a,C))
        self.split=dataset()

    @torch.no_grad()
    def encode(self,ids):
        x,n,c,a,b=prepare(self.w,ids)
        assert (c>1).all()
        m=masks(x,c)
        return x,n,c,a,b,m

    def forward(self,batch,kind,theta=None,collect=None,probe=None):
        x,n,c,a,b,m=batch
        idx,other,_=m
        w=self.w
        thin=kind.endswith("_thin")
        kind=kind.removesuffix("_thin")
        for j,name in enumerate(INNER):
            x,h=preffn(w,x,name)
            if kind=="teacher":
                x=x+ffn(w,h,name)
                continue
            pos=h.flatten(0,1)
            q=pos.index_select(0,idx).reshape(-1,K,h.size(-1))
            z=q.mean(1)
            u,g=mat(w,z,name+".fc1").chunk(2,-1)
            hidden=u*F.silu(g)
            if kind=="raw":
                y=mat(w,hidden,name+".fc2")
            else:
                M,bias,A,a0,C=self.weights[j]
                if thin:
                    v=hidden@A+a0
                    y=mat(w,hidden,name+".fc2")+self.constant[j]
                else:
                    y=F.linear(hidden,M,bias)
                if kind!="B":
                    if not thin:
                        v=hidden@A+a0
                    if j==0:
                        s=sketch(q,self.P,kind!="gate")
                        if kind=="shuffle":
                            s=s[shuffle_index(c,x.device)]
                        if collect is not None:
                            collect.update(order=s,gate=sketch(q,self.P,False),v=[],leaves=[])
                    if collect is not None:
                        delta=torch.zeros_like(v,requires_grad=True)
                        collect["v"].append(unit(v.detach()))
                        collect["leaves"].append(delta)
                    else:
                        delta=.25*torch.tanh(features(v,s)@theta[j])
                    y=y+(v*(.25+delta if thin else delta))@C
                elif thin:
                    y=y+(v*.25)@C
            other_y=ffn(w,pos.index_select(0,other),name)
            out=pos.new_empty(pos.shape)
            out.index_copy_(0,idx,y.to(pos.dtype)[:,None,:].expand(-1,K,-1).reshape(-1,h.size(-1)))
            out.index_copy_(0,other,other_y.to(pos.dtype))
            x=x+out.view_as(h)
            if j==0 and probe is not None:
                x=probe(x,idx)
        return decode(w,x,a,b)[:,PREFIX-1:N-1]

    def vjp(self,batch,ids,ref):
        buf={}
        logits=self.forward(batch,"order",collect=buf)
        lp=logits.log_softmax(-1)
        kl=(ref.exp()*(ref-lp)).sum(-1)
        nll=-lp.gather(-1,ids[:,PREFIX:,None]).squeeze(-1)
        loss=(kl+.1*nll).mean(1).sum()
        grad=torch.stack(torch.autograd.grad(loss,buf["leaves"]))
        assert grad.isfinite().all() and grad.norm()>0
        return dict(grad=grad,gate=buf["gate"],order=buf["order"],v=torch.stack(buf["v"]),
                    kl=kl.detach().mean(1),nll=nll.detach().mean(1)),logits.detach()

    @property
    def constant(self):
        if not hasattr(self,"_constant"):
            self._constant=.25*(self.B["b"]*self.st["gap_scale"]+self.st["gap_mean"])
        return self._constant

def tick():
    torch.cuda.synchronize()
    return time.monotonic()

def smoke():
    start=time.monotonic()
    e=Engine()
    t=tick()
    report=dict(run=RUN,device=torch.cuda.get_device_name(),torch=torch.__version__,
                B_sha=sha(WORK/"B.pt"),stats_sha=sha(WORK/"stats.pt"),setup=t-start,batches=[])
    for n in (2,8):
        ids=batch_ids([r for r in e.split if r[0]=="val"][:n])
        t=tick()
        batch=e.encode(ids)
        ref=e.forward(batch,"teacher").log_softmax(-1)
        f=tick()
        a,y=e.vjp(batch,ids,ref)
        g=tick()
        base=e.forward(batch,"B")
        order=e.forward(batch,"order",torch.zeros(L,R+S+1,R,device="cuda"))
        d=dict(n=n,teacher=f-t,vjp=g-f,other_two=tick()-g,peak=torch.cuda.max_memory_allocated(),
               zero_error=float((base-order).abs().max()),leaf_error=float((base-y).abs().max()),
               grad_norm=float(a["grad"].norm()),kl=float(a["kl"].mean()),groups=len(a["gate"]))
        assert d["zero_error"]<1e-4 and d["leaf_error"]<1e-4
        if n==2:
            x,_,_,aa,bb,m=batch
            z=decode(e.w,inner(e.w,x,m,e.st,{},"raw"),aa,bb)[:,PREFIX-1:N-1]
            torch.testing.assert_close(z,e.forward(batch,"raw"))
            # Suffix perturbation may change routing in the suffix, never the first prediction.
            alt=ids.clone()
            alt[:,PREFIX:]=ids.flip(0)[:,PREFIX:]
            test_theta=torch.randn(L,R+S+1,R,device="cuda")*.005
            first=e.forward(batch,"order",test_theta)[:,0]
            second=e.forward(e.encode(alt),"order",test_theta)[:,0]
            d["suffix_change_max_abs"]=float((first-second).abs().max())
            assert d["suffix_change_max_abs"]<.005
        print(d,flush=True)
        report["batches"].append(d)
    write(OUT/"smoke.json",report)
if __name__=="__main__":
    smoke()
