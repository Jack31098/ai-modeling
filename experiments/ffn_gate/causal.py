"""Single-example, two-segment H-Net. Only the prefix is eligible for compaction."""
from dataclasses import dataclass
from .path import torch, F, INNER, mat, ffn, features, unit, L
from experiments.ffn_english.backbone import ROOT, MID, DEEP, CORE, rms, attn, mamba


def outer(w,x,block,layout,past,save):
    if not x.size(1):
        return x
    for j,kind in enumerate(layout):
        p=f"{block}.layers.{j}"
        h=rms(x,w[p+".norm1.weight"])
        if kind=="m":
            x=x+mamba(w,h,p+".mixer",past=past,retain=save)
        else:
            x=x+attn(w,h,p+".mixer",32,past=past,retain=save)
            x=x+ffn(w,rms(x,w[p+".norm2.weight"]),p+".mlp")
    return rms(x,w[block+".rmsnorm.weight"])


@dataclass
class Route:
    residual: torch.Tensor
    at: torch.Tensor
    p: torch.Tensor


def route(w,x,block,layout,past,save):
    x=outer(w,x,block+".encoder",layout,past,save)
    p=block+".routing_module"
    if not x.size(1):
        empty=x.new_empty(0,dtype=torch.long)
        return x,Route(x,empty,x.new_empty(0))
    q=F.normalize(mat(w,x,p+".q_proj_layer"),dim=-1)
    k=F.normalize(mat(w,x,p+".k_proj_layer"),dim=-1)
    if save is not None:
        save[p+".q"]=q[:,-1:].clone()
    if past is None:
        prob=F.pad(((1-(q[:,:-1]*k[:,1:]).sum(-1))*.5).clamp(0,1),(1,0),value=1)
    else:
        prev=torch.cat([past[p+".q"],q[:,:-1]],1)
        prob=((1-(prev*k).sum(-1))*.5).clamp(0,1)
    at=(prob[0]>.5).nonzero().flatten()
    return x[:,at],Route(mat(w,x,block+".residual_proj"),at,prob[0,at])


def encode(w,ids,past=None,save=None):
    assert ids.ndim==2 and ids.size(0)==1
    h=F.embedding(ids,w["embeddings.weight"])
    h,a=route(w,h,ROOT,"mmmm",past,save)
    h,b=route(w,h,MID,"Tmmmm",past,save)
    x=torch.cat((h,w[DEEP+".pad_dimension"].expand(1,h.size(1),-1)),-1)
    return x,a,b


def pool(x,b,fold):
    # Work only on the already-observed rows of this prefix. Never consult the suffix.
    n=x.size(1)
    g=n//4 if fold else 0
    cut=4*g
    closes=torch.arange(n,device=x.device)
    if not g:
        return x.clone(),b,closes,0
    groups=x[:,:cut].reshape(1,g,4,-1)
    compact=torch.cat((groups.mean(2),x[:,cut:]),1)
    end=torch.cat((closes[3:cut:4],closes[cut:]))
    # Apply the four EMA retentions together at the fourth event. At earlier
    # positions the decoder can only see the previous closed output.
    p=1-(1-b.p[:cut].clamp(1e-4,1-1e-4).reshape(g,4)).prod(-1)
    route_b=Route(b.residual,b.at[end],torch.cat((p,b.p[cut:])))
    return compact,route_b,end,g


def inner(e,x,positions,mode,groups,theta,past,save,trace):
    w=e.w
    if not x.size(1):
        return x[...,:1024]
    for j,name in enumerate(INNER):
        block=name.removesuffix(".mlp")
        h=rms(x,w[block+".norm1.weight"])
        x=x+attn(w,h,block+".mixer",48,positions=positions,past=past,retain=save,trace=trace)
        z=rms(x,w[block+".norm2.weight"])
        if not groups or mode in ("raw","dense"):
            x=x+ffn(w,z,name)
            continue
        up,gate=mat(w,z,name+".fc1").chunk(2,-1)
        h=up*F.silu(gate)
        update=mat(w,h,name+".fc2")
        _,_,A,a,C=e.weights[j]
        v=h[:,:groups]@A+a
        gain=.25
        if mode=="mean":
            if j==0:
                # Input-compatible with the gate but contextualization now uses
                # one row. The original four post-attention states never exist.
                s=unit(z[0,:groups]@e.P)
            gain=.25+.25*torch.tanh(features(v[0],s)@theta[j])
        else:
            assert mode=="B"
        update[:,:groups]+=(v*gain)@C+e.constant[j]
        x=x+update
    return rms(x,w[CORE+".rmsnorm.weight"])[...,:1024]


def expand(h,r,key,past,save):
    assert h.size(1)==r.at.numel()==r.p.numel()
    prior=h.new_zeros(1,1,h.size(-1)) if past is None else past[key]
    if r.p.numel():
        p=r.p.clamp(1e-4,1-1e-4)
        sums=(-p.double()).log1p().cumsum(0)
        causal=(sums[:,None]-sums[None]).float()
        causal.masked_fill_(torch.ones_like(causal,dtype=torch.bool).triu(1),-torch.inf)
        vals=(causal.exp()*p[None])@h[0]+sums.float().exp()[:,None]*prior[0]
        vals=torch.cat((prior,vals[None]),1)
    else:
        vals=prior
    if save is not None:
        save[key]=vals[:,-1:].clone()
    # searchsorted(..., right=True) counts only events at or before this step.
    route=torch.searchsorted(r.at.contiguous(),torch.arange(r.residual.size(1),device=h.device),right=True)
    return vals[:,route]+r.residual


def decoder_input(w,h,a,b,past,save):
    x=expand(h,b,"mid.ema",past,save)
    return from_middle(w,x,a,past,save)


def from_middle(w,x,a,past,save):
    """Continue from the middle decoder input, including the original skip."""
    x=outer(w,x,MID+".decoder","mmmmT",past,save)
    return expand(x,a,"root.ema",past,save)


@dataclass(frozen=True)
class Seam:
    kv: dict
    outer: dict
    next_position: int
    anchor: torch.Tensor


def prefill(e,encoded,encoder_state,mode,theta):
    x,a,b=encoded
    z,r,pos,g=pool(x,b,mode!="dense")
    cache,history,trace={},dict(encoder_state),[]
    h=inner(e,z,pos,mode,g,theta,None,cache,trace)
    # Hold out the final decoder input. No prefix logits cross the seam.
    y=decoder_input(e.w,h,a,r,None,history)
    outer(e.w,y[:,:-1],ROOT+".decoder","mmmm",None,history)
    normal=Seam(cache,history,x.size(1),y[:,-1:].clone())
    # Strict cut. One terminal inner output, its KV and the original next
    # position survive. No prefix router, skips, outer KV, EMA or recurrent state.
    strict=Seam(cache,{},x.size(1),h[:,-1:].clone())
    return normal,strict,trace


def resume(e,seam,observed):
    """Fresh next-byte logits, then one logit per newly observed byte. No prefix argument."""
    w=e.w
    past=seam.outer or None
    if past is None:
        # A single clean decoder event seeds the strict readout without skips.
        anchor=outer(w,seam.anchor,MID+".decoder","mmmmT",None,None)
        past={}
        # The strict suffix starts a new encoder sequence. Do not feed original
        # routing or any earlier byte to the suffix encoder.
        enc_past=None
    else:
        anchor=seam.anchor
        enc_past=past
    trace=[]
    if observed.size(1):
        x,a,b=encode(w,observed,enc_past)
        positions=seam.next_position+torch.arange(x.size(1),device=x.device)
        h=inner(e,x,positions,"dense",0,None,seam.kv,None,trace)
        y=decoder_input(w,h,a,b,enc_past,None)
        anchor=torch.cat((anchor,y),1)
    decoded=outer(w,anchor,ROOT+".decoder","mmmm",enc_past,None)
    return mat(w,decoded,"lm_head"),trace
