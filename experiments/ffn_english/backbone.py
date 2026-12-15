"""Batched FP32 replay of the local H-Net reference. No cross-example attention."""
from experiments.hnet_rocm.bootstrap import RUNTIME
import torch
import torch.nn.functional as F
from experiments.hnet_rocm.reference import rms, load_config, ReferenceHNet
from experiments.ffn_depth_collect import checkpoint, INNER
from .data import PREFIX, N

ROOT="backbone"
MID=ROOT+".main_network"
DEEP=MID+".main_network"
CORE=DEEP+".main_network"
K=4

def mat(model, x, name):
    return F.linear(x,model[name+".weight"],model.get(name+".bias"))

def ffn(w, h, name):
    u,g=mat(w,h,name+".fc1").chunk(2,-1)
    return mat(w,u*F.silu(g),name+".fc2")

def scan(x,dt,a,b,c,chunk=32,*,initial=None,save=None):
    # SSD blocks: inside each block by matrix products, across blocks by recurrence.
    B,L,H,P=x.shape
    m=b.shape[-1]
    n=(L+chunk-1)//chunk
    def block(t):
        t=t.flatten(2)
        return F.pad(t,(0,0,0,n*chunk-L)).reshape(B,n,chunk,-1)
    x=block(x).reshape(B,n,chunk,H,P).transpose(2,3)
    dt=block(dt).transpose(2,3)
    b,c=block(b),block(c)
    x=x*dt.unsqueeze(-1)
    sums=(dt*a[:,None]).cumsum(-1)
    mask=torch.ones(chunk,chunk,device=x.device,dtype=torch.bool).triu(1)
    decay=(sums.unsqueeze(-1)-sums.unsqueeze(-2)).masked_fill(mask,-torch.inf).exp()
    local=(decay*(c@b.transpose(-2,-1)).unsqueeze(2))@x
    end=sums[...,-1:]
    updates=(x*(end-sums).exp().unsqueeze(-1)).transpose(-1,-2)@b.unsqueeze(2)
    scale=end.exp().unsqueeze(-1)
    states=[torch.zeros_like(updates[:,0]) if initial is None else initial]
    for i in range(n-1):
        states.append(scale[:,i]*states[-1]+updates[:,i])
    if save is not None:
        save(scale[:,-1]*states[-1]+updates[:,-1])
    carry=(c.unsqueeze(2)@torch.stack(states,1).transpose(-2,-1))*sums.exp().unsqueeze(-1)
    return (local+carry).transpose(2,3).reshape(B,n*chunk,H,P)[:,:L]

def mamba(w,h,name,*,past=None,retain=None):
    B,L,d=h.shape
    nh=w[name+".dt_bias"].numel()
    z,bc,dt=mat(w,h,name+".in_proj").split([2*d,2*d+256,nh],-1)
    # Four-tap depthwise causal convolution, no cuDNN/miopen compilation required.
    kernel=w[name+".conv1d.weight"][:,0,:]
    old=F.pad(bc,(0,0,3,0)) if past is None else torch.cat((past[name+".conv"],bc),1)
    if retain is not None:
        retain[name+".conv"]=old[:,-3:].contiguous().clone()
    t=w[name+".conv1d.bias"]
    for j in range(4):
        t=t+old[:,j:j+L]*kernel[:,j]
    xx,b,c=F.silu(t).split([2*d,128,128],-1)
    xx=xx.reshape(B,L,nh,64)
    dt=F.softplus(dt+w[name+".dt_bias"])
    initial=None if past is None else past[name+".ssm"]
    save=None if retain is None else lambda state: retain.__setitem__(name+".ssm",state)
    y=scan(xx,dt,-w[name+".A_log"].exp(),b,c,initial=initial,save=save)+xx*w[name+".D"][:,None]
    out=rms(y.reshape(B,L,2*d)*F.silu(z),w[name+".norm.weight"])
    return mat(w,out,name+".out_proj")

def attn(w,h,name,rot,*,positions=None,past=None,retain=None,trace=None):
    B,L,d=h.shape
    q,k,v=mat(w,h,name+".Wqkv").reshape(B,L,3,16,d//16).unbind(2)
    inv=10000.0**(-torch.arange(0,rot,2,device=h.device).float()/rot)
    prev=0 if past is None else past[name+".K"].shape[-2]
    if positions is None:
        positions=torch.arange(prev,prev+L,device=h.device)
    angle=positions.float()[:,None]*inv
    co,si=angle.cos()[:,None],angle.sin()[:,None]
    def rotate(t):
        a,b=t[...,:rot].chunk(2,-1)
        return torch.cat((a*co-b*si,b*co+a*si,t[...,rot:]),-1).transpose(1,2)
    q,k=rotate(q),rotate(k)
    v=v.transpose(1,2)
    if past is not None:
        k=torch.cat((past[name+".K"],k),-2)
        v=torch.cat((past[name+".V"],v),-2)
    if retain is not None:
        # In particular V must never pin the original interleaved QKV storage.
        k=retain[name+".K"]=k.clone(memory_format=torch.contiguous_format)
        v=retain[name+".V"]=v.clone(memory_format=torch.contiguous_format)
    mask=torch.ones(L,L+prev,device=h.device,dtype=torch.bool).triu(1+prev)
    if rot==32 and L+prev>1024:
        mask=mask|torch.ones_like(mask).tril(prev-1024)
    score=((q@k.transpose(-2,-1))*(q.size(-1)**-.5)).masked_fill(mask,-torch.inf)
    if trace is not None:
        trace.append([h.shape[1],q.shape[-2],k.shape[-2]-prev,v.shape[-2]-prev,
                      prev,score.shape[-2],score.shape[-1],k.shape[-2],v.shape[-2]])
    y=score.softmax(-1)@v
    return mat(w,y.transpose(1,2).reshape(B,L,d),name+".out_proj")

def outer(w,x,name,layout):
    for j,kind in enumerate(layout):
        block=f"{name}.layers.{j}"
        t=rms(x,w[block+".norm1.weight"])
        x=x+(mamba(w,t,block+".mixer") if kind=="m" else attn(w,t,block+".mixer",32))
        if kind=="T":
            x=x+ffn(w,rms(x,w[block+".norm2.weight"]),block+".mlp")
    return rms(x,w[name+".rmsnorm.weight"])

def gather(h,idx):
    return h.gather(1,idx[...,None].expand(-1,-1,h.size(-1)))

def encode(w,x,names,lengths,layout):
    h=outer(w,x,names+".encoder",layout)
    p=names+".routing_module"
    q=F.normalize(mat(w,h[:,:-1],p+".q_proj_layer"),dim=-1)
    k=F.normalize(mat(w,h[:,1:],p+".k_proj_layer"),dim=-1)
    prob=F.pad(((1-(q*k).sum(-1))*.5).clamp(0,1),(1,0),value=1)
    pos=torch.arange(h.shape[1],device=x.device)[None]
    mask=(prob>.5)&(pos<lengths[:,None])
    lens=mask.sum(1)
    where=pos.masked_fill(~mask,h.shape[1]).sort(1).values[:,:int(lens.max())].clamp_max(h.shape[1]-1)
    selected=prob.gather(1,where)
    expand=mask.long().cumsum(1)-1
    return gather(h,where),lens,dict(idx=where,expand=expand,selected=selected,
        chosen=torch.where(mask,prob,1-prob),res=mat(w,h,names+".residual_proj"))

def dechunk(h,state):
    p=state["selected"].clamp(1e-4,1-1e-4)
    # FP64 prefix sums avoid subtractive cancellation on long saturated spans.
    s=(-p.double()).log1p().cumsum(1)
    mask=torch.ones(p.shape[1],p.shape[1],device=p.device,dtype=torch.bool).triu(1)
    a=(s[:,:,None]-s[:,None,:]).float().masked_fill(mask,-torch.inf).exp()*p[:,None,:]
    # Reference STE.forward returns ones. The chosen probability is gradient-only.
    return gather(a@h,state["expand"])+state["res"]

def prepare(w,ids):
    x=F.embedding(ids,w["embeddings.weight"])
    lengths=torch.full((len(x),),ids.shape[1],device=ids.device)
    x,n,a=encode(w,x,ROOT,lengths,"mmmm")
    x,n,b=encode(w,x,MID,n,"Tmmmm")
    x=torch.cat([x,w[DEEP+".pad_dimension"].expand(*x.shape[:2],-1)],-1)
    starts=a["idx"].gather(1,b["idx"])
    valid=torch.arange(x.shape[1],device=x.device)[None]<n[:,None]
    count=((starts<PREFIX)&valid).sum(1)//K
    return x,n,count,a,b

def decode(w,x,a,b):
    x=rms(x,w[CORE+".rmsnorm.weight"])[...,:1024]
    x=outer(w,dechunk(x,b),MID+".decoder","mmmmT")
    return mat(w,outer(w,dechunk(x,a),ROOT+".decoder","mmmm"),"lm_head")

def preffn(w,x,name):
    block=name.removesuffix(".mlp")
    x=x+attn(w,rms(x,w[block+".norm1.weight"]),block+".mixer",48)
    return x,rms(x,w[block+".norm2.weight"])

def model(device="cuda"):
    return ReferenceHNet(checkpoint(),load_config(),device=device,scan="blocks",dechunk_mode="ema-fp32-step").eval().requires_grad_(False)
