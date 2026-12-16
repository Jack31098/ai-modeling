"""One boundary after layer 13. No past-token logits are returned or replaced."""
from dataclasses import dataclass
from .assets import DynamicCache,torch
from .rules import dense
from transformers.models.qwen3.modeling_qwen3 import rotate_half

CUT=14
LAYERS=28
METHODS=("rule_last","rule_mean","rule_recency","fixed_mean","rule_mean_mass","kv_aligned")


def tensors(cache):
    return [(l.keys,l.values) for l in cache.layers]


def inventory(cache,lo,hi):
    """Verify each FP32 GQA storage individually, excluding temporaries."""
    ptr=set()
    sizes=[]
    for j,(k,v) in enumerate(tensors(cache)):
        n=lo if j<CUT else hi
        for t in (k,v):
            assert t.shape==(1,8,n,128) and t.dtype==torch.float32
            buf=t.untyped_storage()
            assert buf.data_ptr() not in ptr and buf.nbytes()==n*8*128*4
            ptr.add(buf.data_ptr())
        sizes.append(k.untyped_storage().nbytes()+v.untyped_storage().nbytes())
    assert len(sizes)==LAYERS
    return [sum(sizes[:CUT]),sum(sizes[CUT:]),sum(sizes)]


def weights(plan,mode,device):
    # Sparse by construction. The small diagnostic uses a dense pooling matrix.
    n=plan[-1].anchor+1
    m=torch.zeros((len(plan),n),dtype=torch.float32)
    for i,r in enumerate(plan):
        if mode=="last":
            m[i,r.anchor]=1.
        elif mode in ("mean","recency"):
            v=torch.arange(1,r.size+1,dtype=torch.float32) if mode=="recency" else torch.ones(r.size)
            m[i,r.first:r.anchor+1]=v/v.sum()
        else:
            raise ValueError(mode)
    return m.to(device)


def layer_range(net,x,positions,cache,first,last,trace,mass=None):
    core=net.model
    device=x.device
    q=x.size(1)
    old=cache.layers[first].get_seq_length()
    assert positions.shape==(q,)
    pos=positions[None]
    # Physical indices control causality. Original logical indices control RoPE.
    qi=torch.arange(q,device=device)[:,None]+old
    ki=torch.arange(old+q,device=device)[None,:]
    mask=x.new_zeros(q,old+q)
    if mass is not None:
        assert len(mass)<=old+q
        mask[:,:len(mass)]=mass.log()[None,:]*(ki[:,:len(mass)]<qi)
    mask.masked_fill_(ki>qi,torch.finfo(x.dtype).min)
    emb=core.rotary_emb(x,pos)
    for j in range(first,last):
        assert cache.layers[j].get_seq_length()==old
        trace.append(x.shape[1])
        x=core.layers[j](x,attention_mask=mask[None,None],position_ids=pos,
                         past_key_values=cache,use_cache=True,cache_position=positions,
                         position_embeddings=emb)
        assert cache.layers[j].get_seq_length()==old+q
    return x


def readout(net,x):
    return net.lm_head(net.model.norm(x))


def copy_until(net,cache,end):
    c=DynamicCache(config=net.config)
    # update() concatenates on append, leaving the donor tensors unchanged.
    for j,(k,v) in enumerate(tensors(cache)[:end]):
        c.update(k,v,j)
    return c


def lower(net,ids):
    c=DynamicCache(config=net.config)
    trace=[]
    h=layer_range(net,net.model.embed_tokens(ids),torch.arange(ids.size(1),device=ids.device),
                  c,0,CUT,trace)
    assert trace==[ids.size(1)]*CUT
    return h,c


@dataclass
class Prefix:
    cache:DynamicCache
    logits:torch.Tensor
    n:int
    rows:int
    mass:object
    projected:list


def prefill(net,base,plan,method,*,pool=None):
    h,lo=base
    n=h.size(1)
    assert plan[-1].anchor==n-1 and plan[-1].size==1
    # All rows are released by the sole queried position (n-1). Query rows
    # in the historical prefill are internal only. Release times are monotone.
    assert max(r.reveal for r in plan)==n-1
    assert all(a.reveal<=b.reveal for a,b in zip(plan,plan[1:]))
    c=copy_until(net,lo,CUT)
    pos=torch.tensor([r.anchor for r in plan],device=h.device)
    if method=="dense":
        x=h
    elif pool is not None:
        x=pool(plan,h)
        assert x.shape==(1,len(plan),h.shape[-1]) and torch.equal(x[:,-1],h[:,-1])
    else:
        mode="mean" if method.endswith("_mass") else method.split("_")[-1]
        x=weights(plan,mode,h.device)@h
        assert torch.equal(x[:,-1],h[:,-1])
    mass=h.new_tensor([r.size for r in plan]) if method=="rule_mean_mass" else None
    trace=[]
    x=layer_range(net,x,pos,c,CUT,LAYERS,trace,mass)
    assert trace==[len(plan)]*(LAYERS-CUT)
    return Prefix(c,readout(net,x[:,-1:]),n,len(plan),mass,trace)


def kv_control(net,original,plan):
    # A distinct, late intervention. Full dense prefill and first prediction.
    # R(anchor - src) R(src) k = R(anchor) k for this fixed RoPE config.
    c=copy_until(net,original.cache,CUT)
    device=original.logits.device
    w=weights(plan,"mean",device)
    delta=torch.tensor([r.anchor-i for r in plan for i in range(r.first,r.anchor+1)],device=device)
    cos,sin=net.model.rotary_emb(w,delta[None])
    for j,(k,v) in enumerate(tensors(original.cache)[CUT:],CUT):
        framed=k*cos[:,None]+rotate_half(k)*sin[:,None]
        c.update(w@framed,w@v,j)
    return Prefix(c,original.logits.clone(),original.n,len(plan),None,original.projected)


def resume(net,p,ids):
    """Read a teacher-forced continuation without altering the accepted prefix."""
    cache=copy_until(net,p.cache,LAYERS)
    pos=torch.arange(p.n,p.n+ids.size(1),device=ids.device)
    h=net.model.embed_tokens(ids)
    trace=[]
    h=layer_range(net,h,pos,cache,0,CUT,trace)
    h=layer_range(net,h,pos,cache,CUT,LAYERS,trace,p.mass)
    assert trace==[ids.size(1)]*LAYERS
    return readout(net,h),cache


def parity(net,ids):
    n=ids.size(1)-7
    assert n>0
    prefix,continuation=ids[:,:n],ids[:,n:]
    def delta(c,d):
        return max(float((a-b).abs().max()) for pair,other in zip(tensors(c),tensors(d))
                   for a,b in zip(pair,other))
    native=net(prefix,use_cache=True,logits_to_keep=1)
    control=prefill(net,lower(net,prefix),dense(n),"dense")
    first=float((native.logits-control.logits).abs().max())
    kv0=delta(native.past_key_values,control.cache)
    inventory(control.cache,n,n)
    ref=net(continuation,past_key_values=native.past_key_values,use_cache=True)
    got,cache=resume(net,control,continuation)
    inventory(cache,n+7,n+7)
    diff=float((ref.logits-got).abs().max())
    kv1=delta(ref.past_key_values,cache)
    assert max(first,kv0,diff,kv1)<1e-4,(first,kv0,diff,kv1)
    return dict(prefix=n,continuation=7,prefix_logits_max_abs=first,prefix_kv_max_abs=kv0,
                continuation_logits_max_abs=diff,continuation_kv_max_abs=kv1,checked_layers=LAYERS)
