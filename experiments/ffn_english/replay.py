"""Score a held-out suffix after 26-layer interventions. No per-layer teacher state."""
from .backbone import model, prepare, preffn, decode, ffn, INNER, K, mat
from .collect import batch_ids
from .data import WORK, dataset, PREFIX, N
from .heads import Head, start_features, result, WIDTHS
import torch
import torch.nn.functional as F
import time, json, statistics, random, sys

def load(filename):
    return torch.load(WORK/filename,weights_only=True,map_location="cuda")

def masks(x,count):
    nb,seq,d=x.shape
    ix=torch.arange(nb*seq,device=x.device).reshape(nb,seq)
    mask=ix.remainder(seq)<(count*K)[:,None]
    index=ix[mask].view(-1,K)
    other=ix[~mask]
    assert len(index)>0 and len(other)>0
    # Swap initial states within each already closed prefix. Never across books.
    starts=count.cumsum(0)-count
    group_ix=torch.arange(len(index),device=x.device)
    book=torch.searchsorted(starts,group_ix,right=True)-1
    shift=starts[book]+(group_ix-starts[book]+count[book]//2)%count[book]
    return index.flatten(),other,shift

def inner(w,initial,m,stats,heads,kind,alpha=1.,swap=False):
    x=initial
    side=state=None
    idx,other,shift=m
    for j,name in enumerate(INNER):
        x,h=preffn(w,x,name)
        if kind=="teacher":
            x=x+ffn(w,h,name)
            continue
        pos=h.flatten(0,1)
        groups=pos.index_select(0,idx).view(-1,K,h.shape[-1])
        mu=groups.mean(1)
        up,g=mat(w,mu,name+".fc1").chunk(2,-1)
        hidden=up*F.silu(g)
        down=w[name+".fc2.weight"]
        base=F.linear(hidden,down)
        if kind=="pool":
            base=ffn(w,groups,name).mean(1)
        elif kind=="fixed":
            base=base+alpha*stats["gap_mean"][j]
        elif kind!="raw":
            head=heads[kind]
            if j==0 and kind in ("D","E"):
                side=head.initial(start_features(groups),stats)
                if swap:
                    side=side[shift]
            pred,state=head.compute({"z":mu,"h":hidden},stats,side,j,state)
            base=base+alpha*result(kind,pred,up,down)
        out=torch.empty_like(pos)
        out.index_copy_(0,idx,base[:,None,:].expand(-1,K,-1).reshape(-1,h.shape[-1]))
        out.index_copy_(0,other,ffn(w,pos.index_select(0,other),name))
        x=x+out.view_as(h)
    return x

def label(k,g,s):
    return k+("_shift" if s else "")+("_quarter" if g==.25 else "")

def measures(scores,ref,truth):
    lp=scores.double().log_softmax(-1)
    kl=(ref.exp()*(ref-lp)).sum(2)
    nll=-lp.gather(2,truth[...,None]).squeeze(-1)
    top=lp.argmax(-1)==ref.argmax(-1)
    matrix=torch.stack([kl.mean(1),nll.mean(1),top.double().mean(1)],dim=1)
    assert torch.isfinite(matrix).all()
    return matrix.tolist()

@torch.no_grad()
def run():
    start=time.monotonic()
    net=model()
    w=net.w
    stats=load("stats.pt")
    heads={}
    for kind in WIDTHS:
        heads[kind]=Head(kind)
        heads[kind].load_state_dict(load(kind+".pt"))
        heads[kind]=heads[kind].eval().cuda()
    rows=dataset()
    output={"fields":["kl_nats_per_byte","true_nll_nats_per_byte","teacher_top1_agreement"],
            "scored":N-PREFIX,"prefix":PREFIX}
    for phase in ("val","test"):
        seqs=[r for r in rows if r[0]==phase]
        # Four validation windows per book for gain selection. Test uses all eight.
        if phase=="val":
            seqs=seqs[::2]
        trials=[("raw",1,False),("fixed",1,False),("pool",1,False)]
        for kind in WIDTHS:
            trials.append((kind,1,False))
            if phase=="val" or output["gains"][kind]==.25:
                trials.append((kind,.25,False))
            if phase=="test" and kind in ("D","E"):
                trials.append((kind,1,True))
        output[phase]=[]
        for first in range(0,len(seqs),8):
            batch=seqs[first:first+8]
            ids=batch_ids(batch)
            x,n,count,a,b=prepare(w,ids)
            m=masks(x,count)
            assert (count>1).all()
            def scores(kind,gain,swap):
                h=inner(w,x,m,stats,heads,kind,gain,swap)
                return decode(w,h,a,b)[:,PREFIX-1:N-1]
            teacher=scores("teacher",1,False)
            ref=teacher.double().log_softmax(-1)
            truth=ids[:,PREFIX:]
            results=[dict(book=r[1],offset=r[2],groups=nc,scores={})
                     for r,nc in zip(batch,count.tolist())]
            def add(key,y):
                for r,v in zip(results,measures(y,ref,truth)):
                    r["scores"][key]=v
            add("teacher",teacher)
            for kind,gain,swap in trials:
                key=label(kind,gain,swap)
                add(key,scores(kind,gain,swap))
                print(phase,first,key,round(statistics.mean(r["scores"][key][0] for r in results),5),
                      round(time.monotonic()-start,1),flush=True)
            output[phase].extend(results)
            (WORK/"partial.json").write_text(json.dumps(output),encoding="utf8")
        if phase=="val":
            def mean(k):
                return statistics.mean(r["scores"][k][0] for r in output["val"])
            output["gains"]={k:min((0,.25,1),key=lambda g:mean(label(k,g,False) if g else "raw"))
                             for k in WIDTHS}
            print("selected",output["gains"],flush=True)
    output.update(seconds=time.monotonic()-start,peak=torch.cuda.max_memory_allocated())
    (WORK/"replay.json").write_text(json.dumps(output,allow_nan=False),encoding="utf8")

if __name__=="__main__":
    run()
